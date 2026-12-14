# MVTrans (ICRA 2023): multi-view transparent-object perception (depth, segmentation, 3D boxes).
#
# Build:
#   docker build -t osrr/ac-rad__mvtrans:demo .
# Evaluate a released checkpoint on (a subset of) the Syn-TODD test split (GPU needed):
#   docker run --rm --gpus all --shm-size=8g \
#     -v <data>/synthetic_dataset_test_pkl:/data/test:ro \
#     -v <weights>:/weights:ro \
#     -e MVTRANS_CKPT=/weights/views=2-epoch=112-step=411998.ckpt -e MVTRANS_VIEWS=2 \
#     -e MVTRANS_MAX_SAMPLES=200 \
#     osrr/ac-rad__mvtrans:demo
# The demo prints the depth / segmentation / 3D-box metrics of Table IV of the paper and
# "[demo] RESULT: PASS|FAIL". docker/fetch_data.sh downloads the test split (2.05 GB) and weights.
# Training (net_train_multiview.py) needs the 46 GB training split; see CLAUDE.md.
FROM pytorch/pytorch:1.8.1-cuda11.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libopenexr-dev zlib1g-dev libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        numpy==1.21.0 scipy==1.7.0 scikit-image==0.18.2 \
        opencv-python-headless==4.5.3.56 Pillow==9.2.0 matplotlib==3.4.2 \
        pytorch-lightning==1.6.0 torchmetrics==0.9.3 setuptools==59.5.0 \
        wandb==0.12.18 protobuf==3.17.3 zstandard==0.15.2 shortuuid==1.0.1 \
        OpenEXR==1.3.8 pyquaternion==0.9.9 boto3==1.18.1 ipython==7.25.0 \
        colour==0.1.5 scikit-learn==1.1.2 urllib3==1.26.6 requests==2.26.0 \
        cryptography==3.4.8

WORKDIR /opt/MVTrans
COPY . /opt/MVTrans
ENV PYTHONPATH=/opt/MVTrans WANDB_MODE=disabled OPENBLAS_NUM_THREADS=1 \
    MVTRANS_DATA=/data/test MVTRANS_OUT=/tmp/mvtrans_out

RUN useradd -m -u 1000 mvtrans
USER mvtrans
# ResnetEncoder(50, "pretrained") fetches the torchvision ImageNet weights at construction time.
RUN python -c "import torchvision; torchvision.models.resnet50(pretrained=True)"
CMD ["python", "docker/eval_syntodd.py"]
