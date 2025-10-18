import chromadb
from chromadb.utils import embedding_functions
import os
import uuid

#all langchain imports
from langchain_community.document_loaders import JSONLoader
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

import config as cfg

def load_docs(folder, docsToAdd):
    # # Load the contents of the product catalog
    # docs = []

    # #loop through all the files in the directory
    # for d in os.listdir(folder):
    #     path = os.path.join(folder, d)
    #     print(".....Loading doc: {}".format(path))
    #     txtLoader = TextLoader(path)
    #     thisDoc = txtLoader.load()
    #     docs.extend(thisDoc)

    loadedDocs = []
    for d in docsToAdd:
        path = os.path.join(folder, d)
        print(".....Loading doc: {}".format(path))
        txtLoader = TextLoader(path)
        thisDoc = txtLoader.load()
        loadedDocs.extend(thisDoc)

    return loadedDocs

def process_docs(docs):
    #chunk/split
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    return splits

def collection_exists(name):
    collections = cfg.chromaClient.list_collections()
    for collection in collections:
        if collection.name == name:
            return True
    return False

def create_vectorstore(splits):
    collection = cfg.chromaClient.get_or_create_collection(name=cfg.collectionName, embedding_function=cfg.embedder)

    #create a unique doc_id for each split based on source name concatenated with split number
    #will avoid duplicates on re-entry, as long as source name and number of splits remain the same
    doc_ids = [doc.metadata.get("source", str(uuid.uuid4())) + f"-{i}" for i, doc in enumerate(splits)]
    #print("doc_ids: {}".format(doc_ids))

    documents = [d.page_content for d in splits]
    metadatas=[{"source":doc.metadata.get("source", "").replace(cfg.ragSource + "/", "")} for i, doc in enumerate(splits)]
    collection.add(documents=documents, ids=doc_ids, metadatas=metadatas)
    return collection

def get_vectorstore():
    collection = cfg.chromaClient.get_or_create_collection(name=cfg.collectionName, embedding_function=cfg.embedder)
    return collection

def list_collections():
    collections = cfg.chromaClient.list_collections()
    for collection in collections:
        print("Collection: {}".format(collection.name))
        count = collection.count()
        print("   Number of documents: {}".format(count))

def list_documents():
    #list all documents in the collection
    if cfg.vectorStore is None:
        print("Vector store is not initialized")
        return []
    
    docs=[]
    results = cfg.vectorStore.get()
    for elem in results["metadatas"]:
        if elem["source"] not in docs:
            docs.append(elem["source"])
    return docs

def needs_update():
    #check if the vector store needs to be updated
    #for example, if the source documents have changed
    #find time stamp of the vector store
    #if the source documents are newer than the vector store, add to the list of docs
    docsToAdd = []

    vector_store_time = 0
    vector_store_folder = cfg.chromaPath
    f = "chroma.sqlite3"
    path = os.path.join(vector_store_folder, f)
    if os.path.isfile(path):
        vector_store_time = os.path.getmtime(path)
    print("Vector store time: {}".format(vector_store_time))

    source_folder = cfg.ragSource
    #go through all files in the source folder and get the latest time stamp
    latest_time = 0
    for f in os.listdir(source_folder):
        path = os.path.join(source_folder, f)
        if os.path.isfile(path):
            print("Source file: {}".format(path))
            file_time = os.path.getmtime(path)
            print("   File time: {}".format(file_time))
            if file_time > latest_time:
                latest_time = file_time
            if file_time > vector_store_time:
                docsToAdd.append(f)
                print("   File {} is newer than vector store".format(f))
    source_time = latest_time

    #print("Source time: {}, Vector store time: {}".format(source_time, vector_store_time))
    return (source_time > vector_store_time), docsToAdd

def initialize():
    print("Initializing...")
    absPath = os.path.abspath(cfg.chromaPath)
    print("Chroma abs path: {}".format(absPath))

    cfg.chromaClient = chromadb.PersistentClient(
        path=absPath
    )

    cfg.embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    if collection_exists(cfg.collectionName):
        print("Collection {} already exists".format(cfg.collectionName))
        cfg.vectorStore = get_vectorstore()
    else:
        print("Collection {} does not exist. Creating...".format(cfg.collectionName))
        docs = load_docs(cfg.ragSource, os.listdir(cfg.ragSource))
        print("Loaded {} documents".format(len(docs)))
        splits = process_docs(docs)
        print("Processed into {} splits".format(len(splits)))
        cfg.vectorStore = create_vectorstore(splits)
        print("Vector store created with {} splits".format(cfg.vectorStore.count()))

    #count = cfg.vectorStore.count()
    #print("Number of splits in vector store: {}".format(count))

    cfg.documents = list_documents()
    print("Number of documents in vector store: {}".format(len(cfg.documents)))

    # needsUpdate, docsToAdd = needs_update()
    # if needsUpdate:
    #     print("Vector store needs to be updated")
    #     docs = load_docs(cfg.ragSource, docsToAdd)
    #     print("Loaded {} documents".format(len(docs)))
    #     splits = process_docs(docs)
    #     print("Processed into {} splits".format(len(splits)))
    #     cfg.vectorStore = create_vectorstore(splits)
    #     print("Vector store updated with {} documents".format(cfg.vectorStore.count()))
    # else:
    #     print("Vector store does not need to be updated")

if __name__ == "__main__":
    initialize()