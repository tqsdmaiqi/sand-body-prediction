import argparse
from sandbody.data.petrel import run as petrel
from sandbody.core.reproduce import run as reproduce
from sandbody.core.config import load_config
from sandbody.data.features import run as features
from sandbody.data.sampling import run as sampling
from sandbody.core.sample_statistics import run as sample_statistics
from sandbody.models.train import run as train
from sandbody.models.channel import run as channel
from sandbody.core.structure import run as structure
from sandbody.core.evaluate import run as evaluate
from sandbody.core.uncertainty import run as uncertainty
from sandbody.core.ablation import run as ablation
from sandbody.core.plot_validation import run as plot_validation
from sandbody.core.plot_map import run as plot_map

TASKS = {
    "petrel": petrel,
    "reproduce": reproduce,
    "features": features,
    "sampling": sampling,
    "sample_statistics": sample_statistics,
    "train": train,
    "channel": channel,
    "structure": structure,
    "evaluate": evaluate,
    "uncertainty": uncertainty,
    "ablation": ablation,
    "plot_validation": plot_validation,
    "plot_map": plot_map,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    args = parser.parse_args()
    TASKS[args.task](params=load_config(args.task))


if __name__ == "__main__":
    main()
