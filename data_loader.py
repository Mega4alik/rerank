import os
import random
import json
import re
import gzip
from datasets import load_dataset, Dataset
from utils import file_get_contents, file_put_contents, pickle_load, pickle_save

G_CHUNK_SIZE = 200

def split_article_with_fact(article_text, fact_text, chunk_size=200):   
    def _chunk_words(words, chunk_size):        
        result = []
        start = 0
        while start < len(words):
            result.append(" ".join(words[start:start + chunk_size]))
            start += chunk_size
        return result    

    # Helper function to locate fact in article (naive approach)
    def find_fact_indices(words, fact):
        for start_index in range(len(words) - len(fact) + 1):
            if words[start_index:start_index + len(fact)] == fact:
                return start_index, start_index + len(fact)
        return None, None

    # Split both article and fact into lists of words
    article_words = article_text.split()
    if fact_text is None: return _chunk_words(article_words, chunk_size)
    fact_words = fact_text.split()
    fact_len = len(fact_words)

    fact_start, fact_end = find_fact_indices(article_words, fact_words)

    # If the fact isn’t found, just chunk normally
    if fact_start is None:
        return _chunk_words(article_words, chunk_size)

    # Otherwise, chunk in three parts:
    # 1. Everything before the fact
    # 2. A single chunk that contains the entire fact
    # 3. Everything after the fact

    chunks = []

    # Chunk everything before the fact
    start = 0
    while start + chunk_size <= fact_start:
        chunks.append(" ".join(article_words[start:start + chunk_size]))
        start += chunk_size

    # Place the fact-containing chunk (could be bigger than chunk_size if needed)
    # The chunk starts where we left off above and ends at least at fact_end
    # (You can extend chunk_end further if you prefer balancing chunk sizes)
    chunk_end = max(fact_end, start + chunk_size)
    chunks.append(" ".join(article_words[start:chunk_end]))

    # Chunk everything after the fact
    start = chunk_end
    while start < len(article_words):
        chunks.append(" ".join(article_words[start:start + chunk_size]))
        start += chunk_size

    return chunks


def multihop_qa_prepare_data():
    dataset = []
    qas = json.loads(file_get_contents("./data/MultiHopRAG.json"))
    articles = json.loads(file_get_contents("./data/corpus.json"))  
    #print(len(qas), len(articles), qas[0], articles[0])
    for step, qa in enumerate(qas[:]):
        if len(qa["evidence_list"])==0: continue
        question = qa["query"]
        chunks_list, labels_list, urls, chunks_n = [], [], [], 0
        #add evidence chunks(fact, url)
        for ev in qa["evidence_list"]:
            urls.append(ev["url"])
            fact = ev["fact"]
            article_text = next((x for x in articles if x["url"] == ev["url"]), None)['body']
            chunks, labels = split_article_with_fact(article_text, fact, chunk_size=G_CHUNK_SIZE), []           
            chunks_list.append(chunks)
            chunks_n+=len(chunks)
            # double check
            found = False
            for chunk in chunks:
                if fact in chunk:
                    found = True
                    labels.append(1)
                else:
                    labels.append(0)
            labels_list.append(labels)
            assert found == True
        #./endOf add evidence chunks(fact, url)
        #add more chunks
        articles2 = [x for x in articles if x["url"] not in urls]
        random.shuffle(articles2)
        for article in articles2:
            chunks = split_article_with_fact(article["body"], None, chunk_size=G_CHUNK_SIZE)
            if chunks_n + len(chunks) > 511: break
            chunks_list.append(chunks)
            labels_list.append([0] * len(chunks))
            chunks_n+=len(chunks)           
        #./endOf add more chunks

        dataset.append( (question, chunks_list, labels_list) )
    return dataset


def msmarco_prepare_data(mode): #1-train, 2-test
    dataset = load_dataset("microsoft/ms_marco", 'v1.1', split="train" if mode==1 else "validation") #features: ['answers', 'passages', 'query', 'query_id', 'query_type', 'wellFormedAnswers'],  num_rows: 9650    
    datasize, dataset2 = (2000 if mode==1 else 100), []
    dataset = dataset.to_pandas()
    for i in range(datasize):
        chunks_list, labels_list, chunks_n = [], [], 0
        question, passages = dataset["query"][i], dataset["passages"][i]
        labels, chunks = passages["is_selected"], passages["passage_text"] #passa_text is array of passages with length of ~40-150 words
        chunks_list.append(chunks)
        labels_list.append(labels)
        chunks_n+=len(chunks)

        #add more chunks
        indexes = list(range(datasize))
        indexes.remove(i)
        random.shuffle(indexes)
        for j in indexes:
            chunks = dataset["passages"][j]["passage_text"]         
            if chunks_n + len(chunks) > 511: break
            chunks_list.append(chunks)
            labels_list.append([0] * len(chunks))
            chunks_n+=len(chunks)
        #./endOf add more chunks
        
        dataset2.append((question, chunks_list, labels_list))
        #print("msmarco:", i, len(chunks_list), len(labels_list))

    return dataset2



def financebench_prepare_data(dataname):
    arr = json.loads(file_get_contents("./data/financebench_"+dataname+".json"))
    datasize, dataset, chunks_all = min(511, len(arr)), [], []
    for i in range(datasize): chunks_all.append( arr[i]['content'] )

    for x in arr[:datasize]: #idx, content, keywords, questions
        if not "questions" in x: continue
        for question in x["questions"]:
            chunks = chunks_all.copy()
            labels =  [0] * len(chunks)
            labels[x["idx"]] = 1
            dataset.append( (question, [chunks], [labels]) )
    return dataset



def hotpotqa_prepare_data(mode): #[(question, [[chunk1, chunk2, ..]], [[label1, label2, ..]])]
    obj, dataset = json.loads(file_get_contents("./data/hotpotqa/hotpot_train_v1.1.json" if mode==1 else  "./data/hotpotqa/hotpot_dev_distractor_v1.json")), []

    for q in (obj[0:40000] if mode==1 else obj[-100:]): #train _20k_1[0:20k], _20k_2[20k:40k]
        question, sf, answer = q["question"], q["supporting_facts"], q["answer"]
        chunks, labels = [], []
        for x in q["context"]:
            try:
                title, paragraphs = x[0], x[1]
                labels2 = [0] * len(paragraphs)
                for fact in sf:
                    if fact[0]==title: labels2[fact[1]] = 1
                chunks.extend(paragraphs) #v1:chunks_list.append([..]) v2: chunks.extend([..])
                labels.extend(labels2)
            except Exception as e:
                print(e)
        dataset.append( (question, [chunks], [labels], answer) )

    #add more chunks -> 511
    datasize = len(dataset)
    for i, q in enumerate(dataset):
        chunks_n = sum(len(chunks) for chunks in q[1])
        #print("hotpotqa chunks_n before:", chunks_n)
        indexes = list(range(datasize))
        indexes.remove(i)
        random.shuffle(indexes)
        for idx in indexes:
            chunks = random.choice( dataset[idx][1] )
            if chunks_n + len(chunks) <= 511:
                q[1].append(chunks)
                labels = [0] * len(chunks)
                q[2].append(labels)
                chunks_n+=len(chunks)       
    #endOf add more chunks

    #print(dataset[0], datasize)
    return dataset


#==============================
def natural_sort_key(value):
    return tuple(
        (1, int(part)) if part.isdigit() else (0, part.lower())
        for part in re.split(r"(\d+)", str(value))
    )

def bright_prepare_data(subset="documents", split="biology"):
    dataset = load_dataset("xlangai/BRIGHT", subset, split=split)
    print("BRIGHT.dataset_len:", len(dataset))
    indices = sorted(range(len(dataset)), key=lambda index: natural_sort_key(dataset[index]["id"]))
    dataset = dataset.select(indices)
    dataset = dataset.map(lambda x: {"split": split})
    return dataset

def wiki5m_entities():
    #!wget -O "./wikidata5m_text.txt.gz" https://huggingface.co/datasets/intfloat/wikidata5m/resolve/main/wikidata5m_text.txt.gz    
    documents = []
    with gzip.open("./temp/wikidata5m_text.txt.gz", "rt", encoding="utf-8") as f:
        for line in f:
            entity_id, text = line.rstrip("\n").split("\t", 1)
            documents.append({"id":entity_id, "content":text})
    return documents

def wiki5m_questions(available_eids):
    dataset = load_dataset("nace-ai/MegaWikiQA-v1-multihop", split="train")    
    a = []
    for row in dataset:
        if not all(eid in available_eids for eid in row["entity_ids"]): continue
        a.append(row)

    print("dataset_len:", len(a))
    return Dataset.from_list(a)
    
        

if __name__=="__main__":
    #dataset = msmarco_prepare_data()
    #dataset = multihop_qa_prepare_data() 
    #dataset = financebench_prepare_data()
    #dataset = hotpotqa_prepare_data(2)
    bright_prepare_data()

