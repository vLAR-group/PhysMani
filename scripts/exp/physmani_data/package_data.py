import json
import os
from pathlib import Path
import shutil
import random
from physmani_bench import io_utils as common_utils

def get_exist_epi(epi_dir):
    if not epi_dir.exists():
        return 0
    return len(list(epi_dir.glob("episode*")))


def is_task_success(metric_dict_json):
    with open(metric_dict_json, "r") as f:
        metric_dict = json.load(f)
    key = list(metric_dict.keys())[0]
    value = metric_dict[key][0]
    return value > 0


def collect_demos(data_dir, save_dir):
    data_dir = Path(data_dir).absolute()
    save_dir = Path(save_dir).absolute()

    if not data_dir.is_dir():
        raise FileNotFoundError(data_dir)
    if save_dir.exists():
        raise FileExistsError(save_dir)

    episode_dirs = sorted(
        data_dir.glob("lane*/*/episodes/*/variation*/episode*")
    )
    if not episode_dirs:
        raise RuntimeError(f"No collected episodes found in {data_dir}")

    save_dir.mkdir(parents=True)
    sources = []
    task_counts = {}

    for episode_dir in episode_dirs:
        task = episode_dir.parents[1].name
        metric_path = episode_dir / "metric_dict.json"

        if not metric_path.is_file():
            raise FileNotFoundError(metric_path)
        if not is_task_success(metric_path):
            continue

        src_dir = episode_dir / "demo" / episode_dir.name
        for name in (
            "low_dim_obs.pkl",
            "variation_number.pkl",
            "variation_descriptions.pkl",
            "target_state.pkl",
        ):
            if not (src_dir / name).is_file():
                raise FileNotFoundError(src_dir / name)

        dst_episodes = save_dir / task / "all_variations" / "episodes"
        dst_episodes.mkdir(parents=True, exist_ok=True)
        dst_id = get_exist_epi(dst_episodes)
        dst_dir = dst_episodes / f"episode{dst_id}"

        os.symlink(src_dir.resolve(), dst_dir)
        sources.append({
            "task": task,
            "episode": dst_dir.name,
            "source_episode": str(src_dir.resolve()),
            "source_metric": str(metric_path.resolve()),
        })
        task_counts[task] = task_counts.get(task, 0) + 1

    with open(save_dir / "sources.json", "w") as f:
        json.dump(sources, f, indent=2)
        f.write("\n")

    print(f"collect_demos: {len(sources)}/{len(episode_dirs)} episodes kept")
    print(json.dumps(task_counts, indent=2))


def ensemble_data(data_dir1, data_dir2, save_dir):
    data_dirs = [
        Path(data_dir1).absolute(),
        Path(data_dir2).absolute(),
    ]
    save_dir = Path(save_dir).absolute()

    for data_dir in data_dirs:
        if not data_dir.is_dir():
            raise FileNotFoundError(data_dir)
    if save_dir.exists():
        raise FileExistsError(save_dir)

    save_dir.mkdir(parents=True)
    sources = []
    task_counts = {}

    for data_dir in data_dirs:
        episode_dirs = sorted(
            data_dir.glob("*/all_variations/episodes/episode*")
        )
        if not episode_dirs:
            raise RuntimeError(f"No episodes found in {data_dir}")

        for src_dir in episode_dirs:
            if not src_dir.is_dir():
                raise FileNotFoundError(src_dir)

            task = src_dir.parents[2].name
            dst_episodes = save_dir / task / "all_variations" / "episodes"
            dst_episodes.mkdir(parents=True, exist_ok=True)
            dst_id = get_exist_epi(dst_episodes)
            dst_dir = dst_episodes / f"episode{dst_id}"

            os.symlink(src_dir.resolve(), dst_dir)
            sources.append({
                "task": task,
                "episode": dst_dir.name,
                "source_dataset": str(data_dir),
                "source_episode": str(src_dir),
                "resolved_episode": str(src_dir.resolve()),
            })
            task_counts[task] = task_counts.get(task, 0) + 1

    with open(save_dir / "sources.json", "w") as f:
        json.dump(sources, f, indent=2)
        f.write("\n")

    print(
        f"ensemble_data: {len(sources)} episodes, "
        f"{len(task_counts)} tasks"
    )
    print(json.dumps(task_counts, indent=2))

def remove_repeat_demos(
    data_dir,
    save_dir):
    '''
    python3 scripts/run.py remove_repeat_demos \
        --data_dir=data/rmt/20260211_robot_data_v5_genvel/ \
        --save_dir=data/rmt/20260211_robot_data_v5_genvel_repeat/
    '''
    task_epi_pairs = sorted([
        (itm.parents[2].name, itm.name)
        for itm in Path(data_dir).glob("*/all_variations/episodes/episode*")])
    seen_data = {}
    for task, epi in task_epi_pairs:
        var = common_utils.read_pkl(Path(data_dir) / task / 'all_variations/episodes' / epi / "variation_number.pkl")
        target_state = common_utils.read_pkl(Path(data_dir) / task / 'all_variations/episodes' / epi / "target_state.pkl")[var]
        if task in [
            "put_rubbish_in_moving_bin",
            "put_rubbish_in_moving_bin_high_speed",
            'pick_moving_target_on_the_table',
            'pick_moving_target_on_the_table_high_speed',
        ]:
            target_state_str = f"x_{','.join([f'{itm:.2f}' for itm in target_state['x']])}-v_{','.join([f'{itm:.2f}' for itm in target_state['v']])}-a_{','.join([f'{itm:.3f}' for itm in target_state['a']])}"
        elif task in [
            "push_moving_button",
            "push_moving_button_high_speed",
        ]:
            target_state = target_state[0]
            target_state_str = f"x_{','.join([f'{itm:.2f}' for itm in target_state['x']])}-v_{','.join([f'{itm:.2f}' for itm in target_state['v']])}-a_{','.join([f'{itm:.3f}' for itm in target_state['a']])}"
        elif task in [
            "moving_basketball_in_hoop",
            "moving_basketball_in_hoop_high_speed",
        ]:  
            basketball_target_state = target_state[0]
            hoop_target_state = target_state[1]
            target_state_str = f"x_{','.join([f'{itm:.2f}' for itm in basketball_target_state['x']])}-v_{','.join([f'{itm:.2f}' for itm in basketball_target_state['v']])}-a_{','.join([f'{itm:.3f}' for itm in basketball_target_state['a']])}"
            target_state_str += f"-hoop_x_{','.join([f'{itm:.2f}' for itm in hoop_target_state['x']])}-v_{','.join([f'{itm:.2f}' for itm in hoop_target_state['v']])}-a_{','.join([f'{itm:.3f}' for itm in hoop_target_state['a']])}"
        elif task in [
            'insert_onto_rotating_peg',
            'insert_onto_rotating_peg_high_speed',
        ]:
            target_state_str = f"yaw_speed_{target_state['yaw_speed']}-color_name_{target_state['color_name']}"
            target_state_str += f"-ring_position_{','.join([f'{itm:.2f}' for itm in target_state['ring_position']])}-frame_position_{','.join([f'{itm:.2f}' for itm in target_state['frame_position']])}"
        elif task in [
            'beat_the_rotating_buzz',
            'beat_the_rotating_buzz_high_speed',
            'place_cups_on_rotating_frame',
            'place_cups_on_rotating_frame_high_speed',
            'remove_cups_from_rotating_frame',
            'remove_cups_from_rotating_frame_high_speed',
        ]:
            target_state_str = f"frame_position_{','.join([f'{itm:.2f}' for itm in target_state['frame_position']])}-yaw_speed_{target_state['yaw_speed']}"
        else:
            print(task, target_state)
            import pdb; pdb.set_trace()
        if f"{task}-{target_state_str}" in seen_data:
            print(f"Remove {task} {var} {epi} {target_state_str}")
            epi_path = Path(data_dir) / task / 'all_variations/episodes' / epi
            assert epi_path.exists()
            # 这里的 episode 通常是 soft link；只删除链接本身，避免误删真实数据目录
            if epi_path.is_symlink():
                epi_path.unlink()
            else:
                # 兜底：如果不是软链接，保持原逻辑删除目录
                shutil.rmtree(epi_path)
            assert not epi_path.exists()
            continue
        seen_data[f"{task}-{target_state_str}"] = [f"{task}-{var}-{epi}"]
        # print(f"Keep {task} {epi} {target_state_str}")

def sample_demos(
    data_dir,
    save_dir):
    '''
    python3 scripts/run.py sample_demos \
        --data_dir=data/rmt/20260211_robot_data_v5_genvel/test \
        --save_dir=data/rmt/20260211_robot_data_v5_genvel_balanced/test

    data_dir 中的 episode 可能是软连接，save_dir 会指向软连接对应的真实数据路径。
    '''
    task_epi_pairs = [
        (itm.parents[2].name, itm.name)
        for itm in Path(data_dir).glob("*/all_variations/episodes/episode*")]
    # 打乱顺序，避免按遍历顺序导致某些 split 先被填满
    random.shuffle(task_epi_pairs)
    seen_data = {}
    max_num_train, max_num_val, max_num_test = 100, 20, 40
    max_num_split = {
        "train": max_num_train,
        "val": max_num_val,
        "test": max_num_test,
    }
    split_order = ["train", "val", "test"]
    split_weights = [0.6, 0.2, 0.2]
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for task, epi in task_epi_pairs:
        # 按权重随机选 split，若已满则尝试其他 split，避免漏掉 episode
        chosen = random.choices(split_order, weights=split_weights)[0]
        for split in [chosen] + [s for s in split_order if s != chosen]:
            key = f"{task}-{split}"
            if key not in seen_data:
                seen_data[key] = 0
            if seen_data[key] >= max_num_split[split]:
                continue
            src_dir = Path(data_dir) / task / 'all_variations/episodes' / epi
            if not src_dir.exists():
                print(f"[WARN] skip missing: {src_dir}")
                break
            # 解析到真实路径，使 save_dir 指向真实数据而非 data_dir 的软连接
            real_src = src_dir.resolve()
            dst_episodes_dir = save_dir / split / task / 'all_variations/episodes'
            dst_epi = get_exist_epi(dst_episodes_dir)
            dst_dir = dst_episodes_dir / f"episode{dst_epi}"
            dst_dir.parent.mkdir(parents=True, exist_ok=True)
            assert not dst_dir.exists()
            os.symlink(real_src, dst_dir.absolute())
            # print(f"Create soft link from {real_src} -> {dst_dir}")
            seen_data[key] += 1
            break
        else:
            # 所有 split 都已满，跳过该 episode
            pass

if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[3]
    legacy_root = repo_root / "third_party" / "updated_3d_diffuser_actor"

    collect_dir = (
        legacy_root
        / "eval_logs"
        / "physmani_data_20260919_113542_100634"
    )
    test_dir = legacy_root / "data" / "rmt" / "physmani_bench" / "test"
    data_dir = repo_root / "data" / "rmt" / "20260928_physmani_data_dev"
    all_dir = data_dir / "all"

    # Completed: collect successful demonstrations.
    # collect_demos(
    #     data_dir=collect_dir,
    #     save_dir=data_dir / "collected",
    # )

    # Completed: merge collected demonstrations and the existing test set.
    # ensemble_data(
    #     data_dir1=data_dir / "collected",
    #     data_dir2=test_dir,
    #     save_dir=all_dir,
    # )

    # Completed: remove duplicate episode links.
    # remove_repeat_demos(
    #     data_dir=all_dir,
    #     save_dir=all_dir,
    # )

    # random.seed(0)
    # sample_demos(
    #     data_dir=all_dir,
    #     save_dir=data_dir,
    # )

    # total = 0
    # for split in ["train", "val", "test"]:
    #     task_counts = {}
    #     for episode_dir in sorted(
    #         (data_dir / split).glob("*/all_variations/episodes/episode*")
    #     ):
    #         task = episode_dir.parents[2].name
    #         task_counts[task] = task_counts.get(task, 0) + 1

    #     count = sum(task_counts.values())
    #     total += count
    #     print(f"{split}: {count} episodes, {len(task_counts)} tasks")
    #     print(json.dumps(task_counts, indent=2))

    # print(f"TOTAL: {total} episodes")
    from physmani_policy.datasets.dataset_engine import RLBenchReachMovingTargetDataset

    RLBenchReachMovingTargetDataset.package_dataset(
        root=data_dir / "train",
        wm_pred_dir=None,
        save_dir=data_dir / "train_package_compressed",
        camera_names=["front", "8", "16", "36"],
        num_future_frames_obs=1,
    )

    RLBenchReachMovingTargetDataset.package_dataset(
        root=data_dir / "val",
        wm_pred_dir=None,
        save_dir=data_dir / "val_package_compressed",
        camera_names=["front", "8", "16", "36"],
        num_future_frames_obs=1,
    )

    RLBenchReachMovingTargetDataset.package_dataset(
        root=data_dir / "test",
        wm_pred_dir=None,
        save_dir=data_dir / "test_package_compressed",
        camera_names=["front", "8", "16", "36"],
        num_future_frames_obs=1,
    )