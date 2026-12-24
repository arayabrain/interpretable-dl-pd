"""Fig 3 のヒートマップ（IG / Occlusion × タスク × 特徴量）を描画するスクリプト。

スクリプト自身の置かれているディレクトリを既定の基準パスにしているため、
プロジェクトフォルダごと別 PC にコピーしても引数なしで動作する。
別の場所のデータを描きたい場合は --base / --data-dir / --out / --title で上書きする。

集計は Fig 2 (stat_test_barplot.py) と同じく被験者単位: まず被験者ごとにストロークの値を
平均し、次に被験者間で平均する。そのため npz には各タスクの値 "task<N>" と、各行の被験者 ID
"task<N>_subjects" の両方が必要。

使い方:
    python plot_fig3.py                                # 同階層の既定ペアを描画
    python plot_fig3.py --base /path/to/project_root   # 基準ディレクトリだけ差し替え
    python plot_fig3.py \\
        --data-dir Fig3Data_old --out prev.png --title "prev" \\
        --data-dir Fig3Data_current --out this.png --title "this"
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# このスクリプトと同じディレクトリを既定の基準パスとする（絶対パスを書かない）
DEFAULT_BASE = Path(__file__).resolve().parent

# ヒートマップ縦軸の特徴量ラベル（学習時に使う 20ch と同順）
FEATURE_LABELS = [
    "Pressure",
    "Angle",
    "Gyro X",
    "Gyro Y",
    "Gyro Z",
    "Gyro X * Gyro Y * Gyro Z",
    r"SQRT(GyroX$^2$ + GyroY$^2$ + GyroZ$^2$)",
    "Accel X",
    "Accel Y",
    "Accel Z",
    "Accel X * Accel Y * Accel Z",
    r"SQRT(AccelX$^2$ + AccelY$^2$ + AccelZ$^2$)",
    "Vel X",
    "Vel Y",
    "Vel Z",
    r"SQRT(Vel X$^2$ + Vel Y$^2$ + Vel Z$^2$)",
    "Pos X",
    "Pos Y",
    "Pos Z",
    r"SQRT(PosX$^2$ + PosY$^2$ + PosZ$^2$)",
]

# task3 は除外済み（README 記載の理由）。表示順は 9 → 1
# npz 内のキー名と図に出すラベルを分けて管理
TASK_KEYS = ["task9", "task8", "task7", "task6", "task5", "task4", "task2", "task1"]
TASK_LABELS = ["task 9", "task 8", "task 7", "task 6", "task 5", "task 4", "task 2", "task 1"]

# 引数なしで実行したときのデフォルト描画ペア
# (入力フォルダ名, 出力 PNG ファイル名, 図のサブタイトル)
DEFAULT_PAIRS = [
    ("Fig3Data_old", "Fig3_heatmaps_old.png", "Fig3Data_old"),
    ("Fig3Data_current", "Fig3_heatmaps_current.png", "Fig3Data_current"),
]


def participant_means(values: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """ストローク単位の値 [stroke, feature] を被験者ごとに平均し [participant, feature] にする。"""
    if len(values) != len(subjects):
        raise ValueError(f"rows ({len(values)}) and subjects ({len(subjects)}) do not match")
    return np.stack([values[subjects == s].mean(axis=0) for s in np.unique(subjects)])


def load_matrix(npz_path: Path) -> tuple[np.ndarray, list[int]]:
    """被験者単位の平均を [feature, task] 行列にし、タスクごとの被験者数と一緒に返す。"""
    data = np.load(npz_path)
    missing = [f"{key}_subjects" for key in TASK_KEYS if f"{key}_subjects" not in data]
    if missing:
        raise KeyError(f"{npz_path} has no participant IDs ({', '.join(missing)})")
    parts = [participant_means(data[key], data[f"{key}_subjects"]) for key in TASK_KEYS]
    return np.stack([p.mean(axis=0) for p in parts], axis=1), [len(p) for p in parts]


def plot_panel(ax, matrix: np.ndarray, n_participants: list[int], panel_letter: str) -> None:
    """1 パネル分のヒートマップを ax に描く（viridis・白グリッド・枠線非表示）。"""
    im = ax.imshow(matrix, cmap="viridis", aspect="auto", vmin=0)

    # X 軸（タスク）は上側に配置
    ax.set_xticks(np.arange(len(TASK_LABELS)))
    ax.set_xticklabels([f"{t} (n={n})" for t, n in zip(TASK_LABELS, n_participants)], rotation=90)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Task", fontsize=12, labelpad=10)

    # Y 軸（特徴量）
    ax.set_yticks(np.arange(len(FEATURE_LABELS)))
    ax.set_yticklabels(FEATURE_LABELS, fontsize=9)
    ax.set_ylabel("Feature", fontsize=12)

    # 主刻みの線と枠線を消す
    ax.tick_params(axis="both", which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # セルの境界に白い補助線を引く（minor 目盛りを利用）
    ax.set_xticks(np.arange(matrix.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(matrix.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", length=0)

    # パネル記号 (B / C) を左上に配置
    ax.text(
        -0.30, 1.06, panel_letter,
        transform=ax.transAxes,
        fontsize=16, fontweight="bold", va="bottom", ha="left",
    )

    # カラーバー（外枠線は消す）
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_label("Mean attribution across participants")


def make_figure(data_dir: Path, out_path: Path, suptitle: str) -> None:
    """指定フォルダから IG / Occlusion の npz を読み、2 パネル並びの PNG を 1 枚保存する。"""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data dir not found: {data_dir}")

    # 出力先の親ディレクトリは無ければ作成（別 PC で初回実行のとき用）
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ig_mat, ig_n = load_matrix(data_dir / "Fig3b_IG_tasks.npz")
    occ_mat, occ_n = load_matrix(data_dir / "Fig3c_Occlusion_tasks.npz")

    fig, axes = plt.subplots(1, 2, figsize=(15, 8))
    plot_panel(axes[0], ig_mat, ig_n, "B")
    plot_panel(axes[1], occ_mat, occ_n, "C")

    fig.suptitle(suptitle, fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out_path}")


def parse_args() -> argparse.Namespace:
    """既定値はスクリプト同階層基準なので、別 PC でも引数なしで動く想定。"""
    parser = argparse.ArgumentParser(description="Fig3 のヒートマップ (IG / Occlusion) を描く")
    parser.add_argument(
        "--base", type=Path, default=DEFAULT_BASE,
        help="入出力の基準ディレクトリ（既定: このスクリプトと同じ場所）",
    )
    parser.add_argument(
        "--data-dir", type=Path, action="append", default=None,
        help="入力 npz が入ったフォルダ。--out / --title と同回数指定する",
    )
    parser.add_argument(
        "--out", type=Path, action="append", default=None,
        help="出力 PNG パス（--data-dir と対応）",
    )
    parser.add_argument(
        "--title", type=str, action="append", default=None,
        help="図のサブタイトル（--data-dir と対応）",
    )
    return parser.parse_args()


def resolve_pairs(args: argparse.Namespace) -> list[tuple[Path, Path, str]]:
    """CLI 引数を (data_dir, out_path, title) のリストに整形する。

    引数が一切無ければ DEFAULT_PAIRS を base 配下で展開する。
    """
    base = args.base.resolve()

    if not args.data_dir:
        return [(base / d, base / o, t) for d, o, t in DEFAULT_PAIRS]

    data_dirs = args.data_dir
    outs = args.out or []
    titles = args.title or []
    if not (len(data_dirs) == len(outs) == len(titles)):
        raise SystemExit(
            "--data-dir / --out / --title は同じ回数指定してください "
            f"(got {len(data_dirs)}, {len(outs)}, {len(titles)})"
        )

    # 相対パスは base からの相対として解釈する
    def _resolve(p: Path) -> Path:
        return p if p.is_absolute() else (base / p)

    return [(_resolve(d), _resolve(o), t) for d, o, t in zip(data_dirs, outs, titles)]


def main() -> None:
    args = parse_args()
    for data_dir, out_path, title in resolve_pairs(args):
        make_figure(data_dir, out_path, title)


if __name__ == "__main__":
    main()
