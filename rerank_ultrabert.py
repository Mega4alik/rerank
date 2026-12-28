import os
from typing import Optional
from data_loader import bright_prepare_data
import torch
from torch.nn.utils.rnn import pad_sequence
from torch import nn
from sentence_transformers import SentenceTransformer
from transformers import TrainingArguments
from modeling import Model1
from rerank_bert import pickle_load, pickle_save, hashf, OwnTrainer as Trainer1, compute_metrics

emb_model = SentenceTransformer(
    "dmis-lab/UltraBERT-Embed-150M", model_kwargs={"dtype": "bfloat16"}, #"attn_implementation": "flash_attention_2",
)
emb_model.eval()
emb_model.cuda()

@torch.inference_mode
def make_document_embeddings(subset, dataset, append=False):
    global emb_cache
    path = "./temp/rerank_cache.pkl"
    if os.path.exists(path):
        emb_cache = pickle_load(path)
        print("loaded emb_cache len:", len(emb_cache))
        if not append: return emb_cache
    
    bs = 4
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
            if i % (bs*10)==0:
                pickle_save(path, emb_cache)

    pickle_save(path, emb_cache)
    return emb_cache


class DataCollator:
    def __call__(self, features):        
        batch = {"input_values":[],"labels":[]}
        for x in features:
            embs = [emb_model.encode([x["query"]], prompt="Query: ").squeeze(0)] 
            labels = [0]
            for doc in docs:
                embs.append(doc["embedding"])
                label = int(doc["id"] in x["gold_ids"])
                labels.append(label)
            batch["input_values"].append(torch.tensor(embs))
            batch["labels"].append(torch.tensor(labels))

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
        print("logs:", labels.shape, input_values.min(), input_values.max())
        #temp shorten
        input_values = input_values[:,:124,:]
        labels = labels[:, :124]

        x = self.fc1(self.ln1(input_values))
        out = self.llm_model(inputs_embeds=x, output_hidden_states=True)
        pred = self.fc2(out.hidden_states[-1]).squeeze(-1) #B, T
        pred = torch.sigmoid(pred) #0..1

        if labels is None: #inference
            return pred
        else:
            print("forward pred, labels:", pred.shape, labels.shape)
            loss = bce_loss(pred, labels.float())
            return {"loss":loss}    
        

class OwnTrainer(Trainer1):
    pass

#==============
if __name__ == "__main__":
    mode = 1 #4-emb prepare, 1-train, 2-eval
    device = "cuda:0"
    model_id = "dmis-lab/UltraBERT-380M"
    emb_cache = {}
    subset = "biology"
    documents = bright_prepare_data("documents", subset)
    make_document_embeddings(subset, documents, append=(mode==4))
    if mode==4: exit("Only making embeddings")
    
    # prepare docs
    docs = [{ "id": doc["id"], "embedding": emb_cache[subset+"_"+doc["id"]] } for doc in documents]
    mydataset = bright_prepare_data("examples", subset)
    mydataset = mydataset.train_test_split(test_size=0.01 if mode==1 else 0.9, seed=42) #0.01 | 0.5
    train_dataset, test_dataset = mydataset["train"], mydataset["test"] 

    mymodel = Model2(model_id)
    mymodel.to(device)
    bce_loss = nn.BCELoss()
    data_collator = DataCollator()
    training_args = TrainingArguments(
      output_dir="./model_temp/",
      #group_by_length=True, length_column_name="len",
      per_device_train_batch_size=1,
      gradient_accumulation_steps=1,
      gradient_checkpointing=True,
      fp16=False,      
      num_train_epochs=100,
      logging_steps=1,
      save_steps=50,
      eval_strategy="steps",
      eval_steps=50000,
      per_device_eval_batch_size=(100 if mode==2 else 23),
      learning_rate=1e-5,
      dataloader_num_workers=0, #0 to run in main process
      weight_decay=0.005,
      warmup_steps=2,#10,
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
        trainer.train() #"./model_temp/checkpoint-91000"
    elif mode==2: #test
        trainer._load_from_checkpoint("./model_temp/checkpoint-134000")
        trainer.evaluate()


