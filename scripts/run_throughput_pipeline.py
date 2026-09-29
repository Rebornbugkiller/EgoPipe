"""把监督器的绝对截止时间交给管线；不改变任务的质量配置。"""
import argparse
import os

from ego_pipeline.config import load_config
from ego_pipeline.contracts import read_sessions
from ego_pipeline.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if config.get("scheduler") == "streaming":
        config["streaming"]["admission_deadline_epoch"] = float(os.environ["EGO_ADMISSION_DEADLINE"])
        config["streaming"]["deadline_epoch"] = float(os.environ["EGO_RUN_DEADLINE"]) - 30
    result = run_pipeline(read_sessions(args.manifest), config, args.output, print)
    print({key: result.get(key) for key in ["succeeded", "failed", "incomplete", "not_started", "wall_hours"]},
          flush=True)


if __name__ == "__main__":
    main()
