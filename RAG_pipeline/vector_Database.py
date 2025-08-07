import faiss
import numpy as np
import open_ai
from langchain.chat_models import AzureChatOpenAI
import re

llm =  AzureChatOpenAI(
    deployment_name="gpt-35-turbo",
    openai_api_key="enter your api key",
    openai_api_version="enter your api version",
    azure_endpoint="enter your azure endpoint ",
)

class vec_database:
    def __init__(self):
         pass

    def store_in_database(self, embedded_data):
    # Extract just the embedding vectors
        embedding_matrix = np.array([item["embedding"] for item in embedded_data]).astype('float32')
        embedding_dim = embedding_matrix.shape[1]

        # Create FAISS index
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.index.add(embedding_matrix)
        faiss.write_index(self.index, "my_index_file.index")


        # Store text and metadata by vector ID
        self.id_to_chunk = {
            i: {
                "text": embedded_data[i]["text"],
                "metadata": embedded_data[i]["metadata"]
    
            }

            for i in range(len(embedded_data))
        }

        return self.index.ntotal
    
    def extract_date(self,query):
        match = re.search(r'(\d{1,2})/(\d{1,2})/(\d{4})', query)
        if match:
            day, month, year = match.groups()
            return f"{int(day):02d}/{int(month):02d}/{int(year):04d}"

        return None

    
    def search_in_database(self,query_embedded_vector,k,query):
        extracted_date = self.extract_date(query)
        #print(extracted_date)
        query_embedded_vector = np.array([query_embedded_vector], dtype='float32')
        if extracted_date:
        # 3. Pre-filter chunks with that date
            date_chunks = {}
            for i, chunk in self.id_to_chunk.items():
                stored_date = chunk["metadata"].get("date", "").strip()
                if stored_date == extracted_date.strip():
                    date_chunks[i] = chunk

            #print(date_chunks)
            #print("hiiiii")
            #print("Stored dates in id_to_chunk:")
            #for i, chunk in self.id_to_chunk.items():
                #print(f"Chunk {i} date:", chunk["metadata"]["date"])


            if date_chunks:
                # 4. Create temporary FAISS index for filtered chunks
                vectors = [self.index.reconstruct(i) for i in date_chunks.keys()]
                keys = list(date_chunks.keys())  # Preserves mapping from FAISS index to actual index

                temp_index = faiss.IndexFlatL2(len(vectors[0]))
                temp_index.add(np.array(vectors))

                # FAISS search
                D, I = temp_index.search(query_embedded_vector, min(k, len(vectors)))

                # Map FAISS results (0, 1, 2...) to actual IDs using keys[]
                matched_ids = [keys[i] for i in I[0]]
                self.retrieved_chunks = [self.id_to_chunk[i] for i in matched_ids]
                return self.retrieved_chunks
           

        D, I = self.index.search(query_embedded_vector, k)
        self.retrieved_chunks = [self.id_to_chunk[i] for i in I[0]]
        return self.retrieved_chunks

    def get_retrieved_chunks(self):
        for i, chunk in enumerate(self.retrieved_chunks):
           print(f"--- Retrieved Chunk {i+1} ---\n{chunk}\n")
        pass


    def answer_query_with_llm(self, query, k):
    # Assume self.retrieved_chunks is a list of k chunks, where chunk 0 is most relevant
        context = "\n\n".join([
            f"Date: {item['metadata']['date']}\nUser: {item['metadata']['user']}\nText: {item['text']}"
            for item in self.retrieved_chunks[:k]
            ])
        # Build prompt clearly and safely
    
        prompt = (
            f"Context:\n{context}\n\n"
            f"Carefully read and understand the above context.\n"
            f"Based on the context, answer the following question from a first-person point of view, as if you are the one speaking.\n"
            f"Use only first-person language. Do not mention names like 'Dikshita' or refer to anyone in the third person.\n"
            f"Do not copy the exact text from the context. Paraphrase if needed to sound natural and fluent.\n"
            f"Question: {query}\n"
            f"Answer:"
        )

        
        # Call the LLM
        open_ai_obj = open_ai.open_ai_integration(api_key="enter your api key",
                                       api_version="enter your api version",
                                       azure_endpoint="enter your azure endpoint",
                                       model="gpt-35-turbo",
                                       embedding_model="text-embedding-3-large")
        response = open_ai_obj.chat_completions(prompt)
        return response.content