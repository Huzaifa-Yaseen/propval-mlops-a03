"""Launch, deploy, invoke, and remove a PropVal SageMaker training run."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from client.test_client import SAMPLE
from include.ml.workflows import prepare_training


def train(sm, session, args):
    s3 = session.client("s3")
    prefix = f"propval/{args.name}"
    table = Path("artifacts") / "aws" / "training.csv"
    prepare_training(table)
    for filename, path in (("training.csv", table), ("eval_holdout.csv", Path("data/eval_holdout.csv"))):
        s3.upload_file(str(path), args.bucket, f"{prefix}/input/{filename}")
    sm.create_training_job(
        TrainingJobName=args.name, RoleArn=args.role_arn,
        AlgorithmSpecification={"TrainingImage": args.image, "TrainingInputMode": "File"},
        InputDataConfig=[{
            "ChannelName": "train", "DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix", "S3Uri": f"s3://{args.bucket}/{prefix}/input/",
                "S3DataDistributionType": "FullyReplicated",
            }},
        }],
        OutputDataConfig={"S3OutputPath": f"s3://{args.bucket}/{prefix}/output/"},
        ResourceConfig={"InstanceType": args.instance_type, "InstanceCount": 1, "VolumeSizeInGB": 5},
        StoppingCondition={"MaxRuntimeInSeconds": 600},
        HyperParameters={"model-name": args.model_name, "model-version": args.model_version},
    )
    print(f"Waiting for training job {args.name}", flush=True)
    sm.get_waiter("training_job_completed_or_stopped").wait(TrainingJobName=args.name)
    job = sm.describe_training_job(TrainingJobName=args.name)
    if job["TrainingJobStatus"] != "Completed":
        raise SystemExit(job.get("FailureReason", job["TrainingJobStatus"]))
    print(job["ModelArtifacts"]["S3ModelArtifacts"])


def deploy(sm, args):
    job = sm.describe_training_job(TrainingJobName=args.name)
    sm.create_model(
        ModelName=args.name, ExecutionRoleArn=args.role_arn,
        PrimaryContainer={"Image": args.image, "ModelDataUrl": job["ModelArtifacts"]["S3ModelArtifacts"]},
    )
    sm.create_endpoint_config(
        EndpointConfigName=args.name, ProductionVariants=[{
            "VariantName": "AllTraffic", "ModelName": args.name,
            "ServerlessConfig": {"MemorySizeInMB": args.memory, "MaxConcurrency": 2},
        }],
    )
    sm.create_endpoint(EndpointName=args.name, EndpointConfigName=args.name)
    print(f"Waiting for serverless endpoint {args.name}", flush=True)
    sm.get_waiter("endpoint_in_service").wait(EndpointName=args.name)
    print(f"{args.name}: InService")


def invoke(session, args):
    runtime = session.client("sagemaker-runtime", config=Config(read_timeout=70))
    for attempt in range(1, 3):
        started = perf_counter()
        result = runtime.invoke_endpoint(EndpointName=args.name, ContentType="application/json",
                                         Accept="application/json", Body=json.dumps(SAMPLE))
        with result["Body"] as payload:
            print(f"Request {attempt}, {(perf_counter() - started) * 1000:.2f} ms: {payload.read().decode()}")


def delete_if_present(operation, **kwargs):
    try:
        operation(**kwargs)
        return True
    except ClientError as error:
        detail = error.response["Error"]
        message = detail["Message"].lower()
        if detail["Code"] != "ValidationException" or not any(
            phrase in message for phrase in ("could not find", "does not exist", "cannot find")
        ):
            raise
        return False


def cleanup(sm, args):
    if delete_if_present(sm.delete_endpoint, EndpointName=args.name):
        sm.get_waiter("endpoint_deleted").wait(EndpointName=args.name)
    delete_if_present(sm.delete_endpoint_config, EndpointConfigName=args.name)
    delete_if_present(sm.delete_model, ModelName=args.name)
    print(f"Endpoint, endpoint config, and model absent: {args.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    parser.add_argument("--name", required=True, help="Unique training job and endpoint name")
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--bucket", required=True)
    training.add_argument("--role-arn", required=True)
    training.add_argument("--image", required=True)
    training.add_argument("--instance-type", required=True)
    training.add_argument("--model-name", choices=("hist_gb", "random_forest"), required=True)
    training.add_argument("--model-version", default="2.0.0")
    deployer = sub.add_parser("deploy")
    deployer.add_argument("--role-arn", required=True)
    deployer.add_argument("--image", required=True)
    deployer.add_argument("--memory", type=int, choices=(1024, 2048), default=2048)
    sub.add_parser("invoke")
    sub.add_parser("cleanup")
    args = parser.parse_args()
    session = boto3.Session(region_name=args.region)
    sm = session.client("sagemaker")
    if args.command == "train":
        train(sm, session, args)
    elif args.command == "deploy":
        deploy(sm, args)
    elif args.command == "invoke":
        invoke(session, args)
    else:
        cleanup(sm, args)


if __name__ == "__main__":
    main()
