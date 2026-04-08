# Please set MASTER_ADDR and MASTER_PORT for use 
MASTER_ADDR=$1
MASTER_PORT=$2

# use `ip -4 addr show net0` to get the MASTER_ADDR  

FORCE_TORCHRUN=1 NNODES=2 \
NODE_RANK=0 \
MASTER_ADDR=${MASTER_ADDR} \
MASTER_PORT=${MASTER_PORT} \
llamafactory-cli train \
examples/variational_reasoning/initial_reasoning_model.yaml