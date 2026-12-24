#!/bin/bash
# Unattended GPU batch for the Lift9 vs stos 9 um comparison. Runs on the pod.
# Precision: CUDA bf16 autocast (infer_surface.py enables it automatically on CUDA), matching the saved phase 3/4 predictions.
set -u
cd "$(dirname "$0")/.."   # comparison_lift9/ (the original used an absolute path on the GPU pod)
PY=python
export PYTHONUNBUFFERED=1
mkdir -p preds_gpu logs_gpu
CROPS="test_0139_w039 va_0139_w035_0 va_0139_w035_1 test_0211_cropA test_0211_cropB va_0800_s0_0 va_0800_s1_0 va_0800_s2_0"
L9=weights/stos_9um_v8b_ema.pt
STOS=weights/stos-25.57m-linear-fs4.pt
nvidia-smi --query-gpu=name,memory.total --format=csv > logs_gpu/gpu_info.txt
$PY -c "import torch; print(torch.__version__, torch.version.cuda)" >> logs_gpu/gpu_info.txt
sha256sum weights/*.pt > logs_gpu/weights_sha256.txt
echo "START $(date -u +%FT%TZ)" > logs_gpu/progress.txt

run() {  # tag ckpt extra...
  local tag=$1; shift; local ck=$1; shift
  echo "BEGIN $tag $(date -u +%FT%TZ)" >> logs_gpu/progress.txt
  $PY scripts/infer_surface.py --ckpt "$ck" --crops "$@" --tag "$tag" --out-dir preds_gpu --threads 8 > logs_gpu/$tag.txt 2>&1
  echo "END $tag rc=$? $(date -u +%FT%TZ)" >> logs_gpu/progress.txt
}

# --- verification stage ---
run gpu_check_L1_w039 $L9 test_0139_w039 --side 256 --sigma-div 8 --validity tile --batch-size 2
run gpu_check_stos1x_0211B $STOS test_0211_cropB --side 128 --sigma-div 4 --validity voxel --upsample 1 --batch-size 8
run gpu_check_stos2x_w039 $STOS test_0139_w039 --side 128 --sigma-div 4 --validity voxel --upsample 2 --batch-size 4
touch GPU_CHECK_DONE

# --- full runs, priority L1, L4, L3, S1, L2 ---
run L1_lift9_256_official $L9 $CROPS --side 256 --sigma-div 8 --validity tile --batch-size 2
touch L1_DONE
run L4_lift9_128_matched_2x $L9 $CROPS --side 128 --sigma-div 4 --validity voxel --upsample 2 --batch-size 4
touch L4_DONE
run L3_lift9_128_matched_tta4 $L9 $CROPS --side 128 --sigma-div 4 --validity voxel --tta flip4 --batch-size 4
touch L3_DONE
run S1_stos_256_official $STOS $CROPS --side 256 --sigma-div 8 --validity tile --batch-size 2
touch S1_DONE
run L2_lift9_128_matched $L9 $CROPS --side 128 --sigma-div 4 --validity voxel --batch-size 8
touch L2_DONE
echo "ALL_DONE $(date -u +%FT%TZ)" >> logs_gpu/progress.txt
touch ALL_DONE
