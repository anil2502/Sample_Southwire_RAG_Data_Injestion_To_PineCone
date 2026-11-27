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
from Q_A_With_Retriever import ask_rag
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
    judge_llm = ChatOpenAI(model=JUDGE_MODEL, temperature=1)

    query_rag_for_each_gt()
    ragas_dataset = prepare_ragas_evaluation_data()
    
    run_config = RunConfig(
        timeout=600,       # seconds per job (default 180)
        max_workers=5,     # parallel jobs (default 16) – fewer = fewer rate-limit hits
        max_retries=10,
        max_wait=60,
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
    available_cols = [col for col in ['question', 'faithfulness', 'answer_relevancy', 'context_precision', 'context_recall'] 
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



# 📊 Detailed Results per Question:

#     faithfulness  answer_relevancy  context_precision  context_recall
# 0           1.00          0.968407           1.000000             1.0
# 1           1.00          0.594181           1.000000             1.0
# 2           1.00          0.624316           1.000000             1.0
# 3           1.00          0.950622           1.000000             1.0
# 4           1.00          0.547660           1.000000             1.0
# 5           1.00          0.973985           0.250000             1.0
# 6           0.75          0.000000           0.000000             1.0
# 7           1.00          0.854867           0.833333             1.0
# 8           0.00          0.870041           0.000000             0.0
# 9           1.00          0.000000           0.000000             0.0
# 10          1.00          0.975059           0.500000             1.0
# 11          1.00          0.994788           1.000000             1.0
# 12          1.00          1.000000           1.000000             1.0
# 13          0.00          0.940589           0.000000             0.0
# 14          1.00          0.594293                NaN             1.0
# 15          1.00          0.658622                NaN             1.0
# 16           NaN               NaN                NaN             NaN
# 17           NaN               NaN                NaN             NaN
# 18           NaN               NaN                NaN             NaN
# 19           NaN               NaN                NaN             NaN
# 20           NaN               NaN                NaN             NaN
# 21           NaN               NaN                NaN             NaN
# 22          1.00          0.974776           1.000000             1.0
# 23          0.75          0.972628           0.000000             0.0
# 24          1.00          0.615241           0.866667             1.0
# 25          1.00          0.754586           1.000000             1.0
# 26          1.00          0.910743           0.750000             1.0
# 27          0.50          0.656082           1.000000             1.0
# 28          1.00          0.838814           0.887500             1.0
# 29          1.00          0.844301           1.000000             1.0
# 30          1.00          0.000000           0.000000             0.0
# 31          1.00          0.615022           1.000000             1.0
# 32          1.00          0.700822           1.000000             1.0
# 33          1.00          0.757487           0.583333             1.0
# 34          1.00          0.000000           0.000000             0.0
# 35          1.00          0.688563           0.583333             1.0
# 36          1.00          0.909927           0.333333             1.0
# 37          1.00          0.000000           0.000000             0.0
# 38          1.00          0.883397           0.000000             0.5
# 39          1.00          0.000000           0.000000             0.0
# 40          1.00          0.856620           0.500000             1.0
# 41          0.60          0.974586           0.533333             1.0
# 42          0.25          0.830185           0.000000             0.0
# 43          1.00          0.911967           0.700000             0.0
# 44          1.00          0.615325           0.887500             1.0
# 45          1.00          0.000000           0.755556             0.5
# 46          1.00          0.000000           1.000000             1.0
# 47          1.00          0.000000           0.950000             1.0
# 48          1.00          0.000000           0.000000             1.0
# 49          1.00          0.000000           1.000000             1.0


# the Averages

# Metric	            Mean	    Rows scored
# faithfulness  	    0.9057	    44 / 50
# answer_relevancy	    0.6104	    44 / 50
# context_precision	    0.5932	    42 / 50
# context_recall	    0.7500	    44 / 50
                