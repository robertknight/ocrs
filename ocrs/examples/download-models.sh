#!/bin/sh

# Note: The long-term stability of these URLs is not guaranteed. If you are
# shipping a tool that uses Ocrs, bundle or host your own copy of the models.
DETECTION_MODEL="https://robertknight.me.uk/ocrs-models/text-detection.onnx"
RECOGNITION_MODEL="https://robertknight.me.uk/ocrs-models/text-recognition.onnx"

curl -fLO "$DETECTION_MODEL"
curl -fLO "$RECOGNITION_MODEL"
