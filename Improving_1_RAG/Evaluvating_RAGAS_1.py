import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")
warnings.filterwarnings("ignore", message=".*from 'ragas.metrics' is deprecated.*")
import pandas as pd

from southwire_ground_truth import EVALUATION_QUESTIONS
from ragas import evaluate, RunConfig
from datasets import Dataset
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
    answer_similarity
)
from Q_A_With_Retriever_1 import ask_rag
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


EMBEDDING_MODEL = "text-embedding-3-small"
JUDGE_MODEL = "gpt-4.1-mini"     # Stronger model for evaluation
evaluation_results = []

metrics = [
    faithfulness,        # Is answer grounded in context?
    answer_relevancy,    # Is answer relevant to question?
    context_precision,   # Are relevant docs ranked higher?
    context_recall,      # Does context have all needed info?
    answer_correctness,  # Is answer factually correct?
    answer_similarity    # Semantic similarity to ground truth
]

def query_rag_for_each_gt():    
    for i, item in enumerate(EVALUATION_QUESTIONS, 1):
        print(f"Processing question {i}/{len(EVALUATION_QUESTIONS)}: {item['question'][:50]}...")
        
        # Run RAG
        result = ask_rag(item['question'])
        result["ground_truth"] = item["ground_truth"]

        evaluation_results.append(result)
    print(f"\n Processed all {len(evaluation_results)} questions")

def prepare_ragas_evaluation_data():
    
    print("------evaluation_results[0]")
    # print(evaluation_results[0])    
    ragas_data = {
        "question":     [r["question"] for r in evaluation_results],
        "answer":       [r["answer"] for r in evaluation_results],
        "contexts":     [r["contexts"] for r in evaluation_results],
        "ground_truth": [r["ground_truth"] for r in evaluation_results]
        }
   
   

    # Create HuggingFace Dataset
    ragas_dataset = Dataset.from_dict(ragas_data)

    print("✅ RAGAS Dataset created")
    print(f"   Columns: {ragas_dataset.column_names}")
    print(f"   Size: {len(ragas_dataset)} samples")
    return ragas_dataset

def run_ragas_evaluation():
    judge_llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0)

    query_rag_for_each_gt()
    ragas_dataset = prepare_ragas_evaluation_data()
    
    run_config = RunConfig(
        timeout=600,       # seconds per job (default 180)
        max_workers=2,     # parallel jobs (default 16) – fewer = fewer rate-limit hits
        max_retries=10,
        max_wait=20,
    )

    results = evaluate(
    dataset=ragas_dataset,
    metrics=metrics,
    llm=judge_llm,
    embeddings=OpenAIEmbeddings(model=EMBEDDING_MODEL),
    run_config=run_config
    
    )
    print("✅ Evaluation complete!")

    results_df = results.to_pandas()

    # Save results to CSV
    results_df.to_csv("southwire_ragas_evaluation_results.csv", index= False)
    print("\n Results saved to 'ragas_evaluvation_results.csv'")


def display_results():
    results_df = pd.read_csv("southwire_ragas_evaluation_results.csv")
    print("📊 Detailed Results per Question:\n")
    
    # Select available columns
    available_cols = [col for col in ['question', 'faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'answer_correctness', 'answer_similarity'] 
                      if col in results_df.columns]
    
    if not available_cols:
        print("Available columns:", results_df.columns.tolist())
        print(results_df)
        return
    
    display_df = results_df[available_cols].copy()
    if 'question' in display_df.columns:
        display_df['question'] = display_df['question'].astype(str).str[:50] + '...'
    print(display_df)
    
   

if __name__ == "__main__":
    run_ragas_evaluation()
    display_results()


#     faithfulness  answer_relevancy  context_precision  context_recall  answer_correctness  answer_similarity
# 0       1.000000          0.988975           0.750000        0.500000            0.444894           0.579575
# 1       0.000000          1.000000           0.500000        0.000000            0.168562           0.674248
# 2       0.000000          0.810354           0.000000        0.000000            0.151881           0.607522
# 3       1.000000          1.000000           0.755556        1.000000            0.784779           0.739121
# 4       1.000000          0.926745           1.000000        1.000000            0.817999           0.700566
# 5       1.000000          0.899475           1.000000        0.000000            0.171525           0.686099
# 6       0.000000          0.804535           0.750000        0.000000            0.191014           0.764055
# 7       1.000000          0.962014           1.000000        1.000000            0.836072           0.719289
# 8       0.500000          0.000000           0.000000        1.000000            0.152487           0.609919
# 9       0.500000          0.944588           0.000000        0.000000            0.172960           0.691876
# 10      1.000000          0.000000           0.000000        0.000000            0.195897           0.783587
# 11      1.000000          0.994788           0.500000        1.000000            0.630979           0.677764
# 12      1.000000          0.845339           0.916667        1.000000            0.854102           0.890094
# 13      1.000000          0.000000           0.000000        0.000000            0.053427           0.213708
# 14      1.000000          0.964717           0.500000        0.500000            0.403332           0.522419
# 15      1.000000          0.936910           0.500000        1.000000            0.926772           0.707110
# 16      1.000000          1.000000           0.416667        1.000000            0.780715           0.722860
# 17      1.000000          0.000000           0.000000        0.000000            0.139302           0.557206
# 18      1.000000          0.656602           0.416667        0.000000            0.477290           0.709161
# 19      1.000000          0.988679           1.000000        1.000000            0.983970           0.935880
# 20      1.000000          0.000000           0.500000        0.000000            0.366415           0.608519
# 21      1.000000          1.000000           0.833333        1.000000            0.628651           0.514604
# 22      1.000000          0.000000           0.000000        0.500000            0.153284           0.613137
# 23      1.000000          0.000000           0.000000        0.000000            0.127606           0.510425
# 24      0.666667          0.740799           0.325000        0.500000            0.728080           0.662319
# 25      0.000000          0.973752           0.250000        0.000000            0.424568           0.698270
# 26      1.000000          0.000000           0.000000        0.000000            0.029817           0.119270
# 27      1.000000          0.891326           0.325000        0.000000            0.654119           0.816476
# 28      1.000000          0.986341           0.805556        1.000000            0.584238           0.622668
# 29      1.000000          1.000000           1.000000        1.000000            0.820978           0.883914
# 30      1.000000          0.000000           1.000000        0.000000            0.486726           0.746904
# 31      1.000000          0.975551           0.200000        1.000000            0.929759           0.719035
# 32      1.000000          0.847450           0.333333        1.000000            0.951252           0.805009
# 33      0.750000          0.000000           0.333333        0.333333            0.587043           0.711810
# 34      1.000000          0.000000           0.000000        0.000000            0.608683           0.934732
# 35      1.000000          0.000000           0.000000        0.000000            0.305447           0.471789
# 36      1.000000          0.913859           0.500000        1.000000            0.949502           0.798010
# 37      0.400000          0.842542           0.866667        1.000000            0.845027           0.713440
# 38      1.000000          0.000000           0.000000        0.000000            0.212825           0.851299
# 39      1.000000          0.000000           0.000000        0.000000            0.026898           0.107590
# 40      0.000000          0.856961           0.000000        0.000000            0.163183           0.652733
# 41      0.000000          0.923677           0.000000        0.000000            0.367346           0.612241
# 42      1.000000          0.000000           0.000000        0.000000            0.044652           0.178610
# 43      0.600000          0.993106           0.000000        0.000000            0.201148           0.804592
# 44      1.000000          0.736160           1.000000        0.500000            0.473158           0.801723
# 45      1.000000          0.000000           0.950000        0.500000            0.308616           0.234449
# 46      1.000000          0.000000           0.755556        1.000000            0.848291           0.393165
# 47      1.000000          0.000000           0.333333        0.000000            0.817113           0.268453
# 48      1.000000          0.000000           0.000000        1.000000            0.818672           0.274686
# 49      1.000000          0.000000           0.805556        1.000000            0.834647           0.338589




# Here are the averages for this run, compared with your first run:

# Metric	            This run	First run	   Change
# faithfulness          0.8283	       0.9057	 🔻 −0.077
# answer_relevancy	    0.5481	       0.6104	 🔻 −0.062
# context_precision	    0.4224	       0.5932	 🔻 −0.171
# context_recall	    0.4467	       0.7500	 🔻 −0.303
# answer_correctness	0.4927	       0.5780	 🔻 −0.085
# answer_similarity 	0.6192	       0.6601	 🔻 −0.041
