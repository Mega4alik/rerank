import os, random
from typing import Optional
import numpy as np 
from datasets import concatenate_datasets
import torch
from torch.nn.utils.rnn import pad_sequence
from torch import nn
from sentence_transformers import SentenceTransformer
from transformers import TrainingArguments
from data_loader import bright_prepare_data, wiki5m_entities, wiki5m_questions
from modeling import Model1
from rerank_bert import pickle_load, pickle_save, hashf, OwnTrainer as Trainer1, compute_metrics

emb_model = SentenceTransformer(
    "dmis-lab/UltraBERT-Embed-150M", model_kwargs={"dtype": "bfloat16"}, #"attn_implementation": "flash_attention_2",
)
emb_model.eval()
emb_model.cuda()

@torch.inference_mode
def make_document_embeddings(subset, dataset, append=False, bs=32):
    global emb_cache
    path = "./temp/rerank_cache.pkl"
    if os.path.exists(path):
        emb_cache = pickle_load(path)
        print("loaded emb_cache len:", len(emb_cache))
        if not append: return emb_cache

    for i in range(0,len(dataset),bs):
        print(f"\rEmb: {i}/{len(dataset)}", end="", flush=True)
        ids, texts = [], []
        for j in range(i, min(i+bs, len(dataset))):
            q = dataset[j]
            h = subset+"_"+q["id"]
            if h not in emb_cache:
                ids.append(q["id"])
                texts.append(q["content"])
        if len(ids)>0: #have new records
            with torch.no_grad():
                embs = emb_model.encode(texts, prompt="") #(bs,768)
                print(embs.shape, "-- shape")
                for j in range(embs.shape[0]):
                    emb_cache[subset+"_"+ids[j]] = embs[j]
            if i % (bs*30)==0:
                print("Saving...")
                pickle_save(path, emb_cache)

    pickle_save(path, emb_cache)
    return emb_cache

def import_embeddings(subsets):
    global emb_cache
    for subset in subsets:
        emb_cache = emb_cache | pickle_load(f"./temp/{subset}_cache.pkl")

class DataCollator_BRIGHT:
    def __call__(self, features):        
        batch = {"input_values":[],"labels":[]}
        max_n = 32000
        for x in features:
            embs, labels = [], []
            leftest, rightest = None, None
            for doc in docs[x["split"]]:
                embs.append(doc["embedding"])
                label = int(doc["id"] in x["gold_ids"])
                if label:
                    if leftest is None: leftest = len(labels) #index
                    rightest = len(labels)
                labels.append(label)
            # optimize range to max_n
            assert leftest is not None and rightest is not None and rightest-leftest < max_n, (leftest, rightest)
            k = max_n-(rightest-leftest)
            leftest = max(0, leftest-k//2)
            rightest += max_n-(rightest-leftest)-1
            # ./endOf optimize range to max_n
            with torch.no_grad():
                embs = [emb_model.encode([x["query"]], prompt="Query: ").squeeze(0)] + embs[leftest:rightest]
            labels = [0] + labels[leftest:rightest]
            batch["input_values"].append(torch.tensor( np.array(embs) ))
            batch["labels"].append(torch.tensor( np.array(labels) ))

        batch["input_values"] = pad_sequence(batch["input_values"], batch_first=True, padding_value=0)
        batch["labels"] = pad_sequence(batch["labels"], batch_first=True, padding_value=0)
        return batch

class DataCollator: #wiki5m
    def __call__(self, features):        
        batch = {"input_values":[],"labels":[]}
        max_n = 32000
        for x in features:
            embs, labels = [], []
            random.shuffle(docs)
            for eid in x["entity_ids"]:
                doc = [x for x in docs[x["split"]] if x["id"]==eid][0]
                embs.append(doc["embedding"])
                labels.append(1)

            for doc in docs[x["split"]]:
                if doc["id"] in x["entity_ids"]: continue #avoid duplicates
                embs.append(doc["embedding"])                
                labels.append(0)
                if len(labels)==max_n: continue

            with torch.no_grad():
                embs = [emb_model.encode([x["question"]], prompt="Question: ").squeeze(0)] + embs
            labels = [0] + labels
            batch["input_values"].append(torch.tensor( np.array(embs) ))
            batch["labels"].append(torch.tensor( np.array(labels) ))

        batch["input_values"] = pad_sequence(batch["input_values"], batch_first=True, padding_value=0)
        batch["labels"] = pad_sequence(batch["labels"], batch_first=True, padding_value=0)
        return batch


class Model2(Model1):
    def forward(self,
        input_values: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        labels: Optional[torch.Tensor] = None
    ):
        x = self.fc1(self.ln1(input_values))
        out = self.llm_model(inputs_embeds=x, output_hidden_states=True)
        pred = self.fc2(out.hidden_states[-1]).squeeze(-1) #B, T
        #pred = torch.sigmoid(pred) #using BCEWithLogitsLoss
        if labels is None: #inference
            return pred
        else:
            loss = bce_loss(pred, labels.float())
            return {"loss":loss}    

    def generate(self, x):
        pred = self.forward(input_values=x)
        return pred
        

class OwnTrainer(Trainer1):    
    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        preds, lables = None, None
        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        for step, inputs in enumerate(eval_dataloader):         
            with torch.no_grad():
                pred = self.model.generate(inputs['input_values'])
                o = compute_metrics({"predictions":pred, "labels":inputs['labels']}, top_k=20)
                if mode==1: return o

#==============
if __name__ == "__main__":
    mode = 4 #4-emb prepare, 1-train, 2-eval
    device = "cuda:0"
    model_id = "dmis-lab/UltraBERT-380M"
    emb_cache = {}
    if mode==4:
        subset = "wiki5m" #"biology"        
        documents = wiki5m_entities() #bright_prepare_data("documents", subset)
        make_document_embeddings(subset, documents, append=True, bs=32)
        exit("Only making embeddings")
    else:
        subsets, docs, datasets = ["wiki5m"], {}, [] #"biology", "robotics"
        import_embeddings(subsets)
        for subset in subsets:
            documents = wiki5m_entities() #bright_prepare_data("documents", subset)            
            docs[subset] = [{ "id": doc["id"], "embedding": emb_cache[subset+"_"+doc["id"]] } for doc in documents if subset+"_"+doc["id"] in emb_cache]
            datasets.append(wiki5m_questions(set(emb_cache.keys())))
    
    mydataset = concatenate_datasets(datasets)
    mydataset = mydataset.train_test_split(test_size=0.01 if mode==1 else 0.9, seed=42) #0.01 | 0.5
    train_dataset, test_dataset = mydataset["train"], mydataset["test"] 

    mymodel = Model2(model_id)
    mymodel.to(device)
    bce_loss = nn.BCEWithLogitsLoss() #pos_weight=torch.tensor(100.0, device=device)  
    data_collator = DataCollator()
    training_args = TrainingArguments(
      output_dir="./model_temp/",      
      per_device_train_batch_size=4,
      gradient_accumulation_steps=2,      
      fp16=False,
      bf16=True,
      num_train_epochs=30,
      logging_steps=1,
      save_steps=10,
      eval_strategy="steps",
      eval_steps=5,
      per_device_eval_batch_size=2,
      learning_rate=1e-4,
      lr_scheduler_type="cosine",
      dataloader_num_workers=0, #0 to run in main process
      #weight_decay=0.005,
      warmup_steps=2,
      save_total_limit=4,
      ignore_data_skip=True,
      remove_unused_columns=False,
      #label_names=["labels"], #attempt to solve eval problem
      metric_for_best_model="eval_accuracy"
    )
    print("\n\nstarting training", len(train_dataset), len(test_dataset))
    trainer = OwnTrainer(
        model=mymodel,
        data_collator=data_collator,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=train_dataset,
        eval_dataset=test_dataset
    )
    if mode==1:
        trainer._load_from_checkpoint("./model_temp/checkpoint-150")
        trainer.train("./model_temp/checkpoint-150")
    elif mode==2: #test
        mymodel.eval()
        trainer._load_from_checkpoint("./model_temp/checkpoint-100")
        trainer.evaluate()