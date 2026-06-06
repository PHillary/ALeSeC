# Original source: https://github.com/ielab/llm-rankers/tree/main/Rank-R1/bright
#
# This script indexes corpora using Pyserini for BRIGHT datasets
#


for dataset in biology earth_science economics psychology robotics stackoverflow sustainable_living pony leetcode aops theoremqa_theorems theoremqa_questions
do
python -m pyserini.index.lucene \
  --collection JsonCollection \
  --input /mnt/data2/lisl/data/BRIGHT_thinkqe/pyserini_corpus/$dataset \
  --index /mnt/data2/lisl/data/BRIGHT_thinkqe//pyserini_indexes/$dataset \
  --generator DefaultLuceneDocumentGenerator \
  --storePositions --storeDocvectors --storeRaw \
  --threads 12
done