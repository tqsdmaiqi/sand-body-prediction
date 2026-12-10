from pathlib import Path
import tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.toml"


def project_path(value):
    """Resolve configured relative paths against the project directory."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(task):
    with CONFIG_PATH.open("rb") as file:
        settings = tomllib.load(file)
    params = dict(settings[task])
    for key in (
        "source_dir",
        "output_csv",
        "work_dir",
        "input_csv",
        "train_csv",
        "valid_csv",
        "predict_csv",
        "channel_grid_csv",
        "grid_attr_csv",
        "real_csv",
        "grid_channel_csv",
        "virtual_csv",
        "out_dir",
        "local_train_csv",
        "out",
        "src",
        "ref",
        "pred_csv",
        "label_csv",
    ):
        if key in params:
            params[key] = project_path(params[key])
    for key in (
        "zone_name",
        "channel_bandwidth",
        "bandwidth_search_space",
        "channel_target_quantile",
        "channel_level_strength",
        "keep_ratio",
        "base_weight",
    ):
        if key in params:
            params[key] = dict(params[key])
    params["csv_options"] = settings["dataset"]["csv"]
    params["output_dir"] = project_path(settings["paths"]["output_dir"])
    params["channel_output"] = project_path(settings["paths"]["channel_output_dir"])
    if task in ("train", "channel", "ablation"):
        section = {
            "train": "brt",
            "channel": "channel_brt",
            "ablation": "ablation_brt",
        }[task]
        params["brt_params"] = settings[section]
    if task == "channel":
        params["gis_database"] = project_path(settings["gis"]["database"])
        params["gis_layer"] = settings["gis"]["channel_layer"]
        params["grid_nrow"], params["grid_ncol"] = params["grid_shape"]
    if task == "structure":
        params["row_n"], params["col_n"] = params["grid_shape"]
    if task == "plot_validation":
        params["pred_col"], params["kind_lbl"] = params["pred_cols"][
            params["pred_kind"]
        ]
    if task == "reproduce":
        params["sampling"] = load_config("sampling")
        params["training"] = load_config("train")
        params["channel"] = load_config("channel")
        params["source_csv"] = project_path(params["source_csv"])
    return params
