from sentence_transformers import SentenceTransformer
#import torch

emb_model = SentenceTransformer(
    "dmis-lab/UltraBERT-Embed-150M", model_kwargs={"dtype": "bfloat16"}, #"attn_implementation": "flash_attention_2",
)


#@torch.inference_mode()
def make_embeddings(mode, dataset):
    queries = ["Win big, click now!"]
    labels = ["spam", "promotional", "announcement"]

    query_embeddings = emb_model.encode(queries, prompt="Instruct: Labeling spam emails\nQuery: ")
    label_embeddings = emb_model.encode(labels, prompt="Label: ")
    print(emb_model.similarity(query_embeddings, label_embeddings))


#==============
if __name__ == "__main__":
    make_embeddings(1, None)
