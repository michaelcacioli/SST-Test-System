#!/bin/bash
# Helper script to upload project files to cloud instance
# Usage: ./upload_to_cloud.sh <instance-ip> <key-file> <user>

if [ $# -lt 2 ]; then
    echo "Usage: $0 <instance-ip> <key-file> [user]"
    echo "Example: $0 54.123.45.67 my-key.pem ubuntu"
    exit 1
fi

INSTANCE_IP=$1
KEY_FILE=$2
USER=${3:-ubuntu}

echo "Uploading project files to $USER@$INSTANCE_IP..."

# Create remote directory
ssh -i "$KEY_FILE" "$USER@$INSTANCE_IP" "mkdir -p SST-Test-System"

# Upload essential files
scp -i "$KEY_FILE" sst_agent.py "$USER@$INSTANCE_IP:~/SST-Test-System/"
scp -i "$KEY_FILE" run.py "$USER@$INSTANCE_IP:~/SST-Test-System/"
scp -i "$KEY_FILE" requirements.txt "$USER@$INSTANCE_IP:~/SST-Test-System/"
scp -i "$KEY_FILE" setup_cloud_gpu.sh "$USER@$INSTANCE_IP:~/SST-Test-System/"

# Upload dataset if it exists locally
if [ -d "iwslt_dataset" ]; then
    echo "Uploading dataset (this may take a while)..."
    scp -r -i "$KEY_FILE" iwslt_dataset "$USER@$INSTANCE_IP:~/SST-Test-System/"
fi

echo "✓ Files uploaded! Now SSH in and run ./setup_cloud_gpu.sh"
