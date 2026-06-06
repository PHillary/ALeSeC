#!/bin/bash
unset JAVA_TOOL_OPTIONS JVM_PATH JDK_HOME JRE_HOME
export JAVA_HOME="/mnt/data2/lisl/software/jdk22"
export PATH="$JAVA_HOME/bin:$PATH"

echo "🔧 JAVA_HOME = $JAVA_HOME"
$JAVA_HOME/bin/java -version

CUDA_VISIBLE_DEVICES=1 python dense_index.py
