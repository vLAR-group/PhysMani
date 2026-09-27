from pathlib import Path
import os
import sys

if __name__ == "__main__":
    gpu_id = int(sys.argv[1])
    num_gpus = int(sys.argv[2])
    split=sys.argv[3]
    data_dir=sys.argv[4]
    task_list = [
        "beat_the_rotating_buzz",
        "beat_the_rotating_buzz_high_speed",
        "insert_onto_rotating_peg",
        "insert_onto_rotating_peg_high_speed",
        "moving_basketball_in_hoop",
        "moving_basketball_in_hoop_high_speed",
        "pick_moving_target_on_the_table",
        "pick_moving_target_on_the_table_high_speed",
        "place_cups_on_rotating_frame",
        "place_cups_on_rotating_frame_high_speed",
        "push_moving_button",
        "push_moving_button_high_speed",
        "put_rubbish_in_moving_bin",
        "put_rubbish_in_moving_bin_high_speed",
        "remove_cups_from_rotating_frame",
        "remove_cups_from_rotating_frame_high_speed",
    ]
    gpu_map_dict = [0,1,2,3,4,5,6,7]
    for task in task_list:
        wm_pred_save_dir=f"{data_dir}/{split}_wm_predictions/"
        episode_id_list = sorted([int(itm.name.split("episode")[-1]) for itm in Path(f"{data_dir}/{split}/{task}/all_variations/episodes/").iterdir()])
        # split episode_id_list into num_gpus chunks
        episode_id_list = [episode_id_list[i::num_gpus] for i in range(num_gpus)]
        episode_id_list = episode_id_list[gpu_id]
        for episode_id in episode_id_list:
            episode_dir=f"{data_dir}/{split}/{task}/all_variations/episodes/episode{episode_id}"
            exp=f"gen_{Path(data_dir).parent.name}_{split}_{task}_ep{episode_id}"
            cmd = f"CUDA_VISIBLE_DEVICES={gpu_map_dict[gpu_id]} python3 -m physmani_wm.offline.run \
                track_gaussian_representation \
                --episode_dir={episode_dir} \
                --save_dir={wm_pred_save_dir} \
                --log_dir=./logs/{exp}/ \
                --cano_frame_id=0 \
                --num_update_ids=-1 \
                --max_iter_cano_gaussian=3500 \
                --max_iter_network=50 \
                --max_iter_gaussian=7 \
                --num_init_gaussian=25000 \
                --cam_names=front,8,16,36 \
                --cam_names_eval=front,8,16,36"
            print(cmd)
            os.system(cmd)

            # cmd = f"CUDA_VISIBLE_DEVICES={gpu_map_dict[gpu_id]} python3 -m physmani_wm.offline.visualize visualize_world_model_update \
            #     logs/{exp}/ \
            #     --num_cam=4 \
            #     --num_future_frames=10"
            # print(cmd)
            # os.system(cmd)

            # cmd = f"mkdir -p {wm_pred_save_dir}/analysis/"
            # print(cmd)
            # os.system(cmd)

            # cmd = f"cp -r logs/{exp}/analysis/world_model_update_10.png {wm_pred_save_dir}/analysis/{task}_{episode_id}_10.png"
            # print(cmd)
            # os.system(cmd)

            cmd = f"rm -rf logs/{exp}/data_dict_cur_t*.pkl"
            print(cmd)
            os.system(cmd)

            cmd = f"rm -rf logs/{exp}/eval_dict_cur_t*.pkl"
            print(cmd)
            os.system(cmd)
