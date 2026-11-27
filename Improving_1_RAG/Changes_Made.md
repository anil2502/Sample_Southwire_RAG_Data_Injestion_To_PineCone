
# 1 Changed the rag_prompt
# 2 Changed the Model to 'gpt-4.1-mini' and made it's temparature field to '0'.
# 3 added Spec number and Source in the chunks page content and also added Source in the metadata
# 4 Split pages text into smaller chunks as 800 token chunk size and overlap 150 tokens
# 5 added flashrank rerank model to improve context precision
<!-- # 6 added filter by spec and it works for more than one spec in the user query.--try to test this more than one spec in the user query -->
# 7 
# 8 fixced the evaluation runs as making temparature is to 0 


# ** Instead of using search_type = similarity in retriever used search_type = mmr 
