from sentence_transformers import SentenceTransformer
from rerank_bert import pickle_load, pickle_save, hashf
import os
from data_loader import bright_prepare_data
#import torch

emb_model = SentenceTransformer(
    "dmis-lab/UltraBERT-Embed-150M", model_kwargs={"dtype": "bfloat16"}, #"attn_implementation": "flash_attention_2",
)
emb_model.eval()

def make_embeddings(mode, dataset, append=False):
    emb_cache = {}
    path = "./temp/rerank_cache.pkl"
    if os.path.exists(path):
        emb_cache = pickle_load(path)
        print("loaded emb_cache len:", len(emb_cache))
        if not append: return emb_cache
    
    for step, q in enumerate(dataset):
        print(f"\rEmb: {step}/{len(dataset)}", end="", flush=True)
        text = q["content"]
        h = hashf(text)
        if h not in emb_cache: 
            emb_cache[h] = emb_model.encode([text], prompt="").squeeze(0) #(768,)            
    pickle_save(path, emb_cache)
    return emb_cache


#==============
if __name__ == "__main__":
    dataset = bright_prepare_data("documents", "biology")
    make_embeddings(1, dataset, append=True)
