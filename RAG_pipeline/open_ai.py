import os
from openai import AzureOpenAI

class open_ai_integration:
    def __init__ (self,api_key,api_version,azure_endpoint,model,embedding_model):
        self.api_key = api_key
        self.api_version = api_version
        self.azure_endpoint = azure_endpoint
        self.model=model
        self.azure_open_ai_client = AzureOpenAI( #azure open ai client 
            api_key=api_key,  
            api_version= api_version,
            azure_endpoint =azure_endpoint
        )
        self.embedding_model = embedding_model


    def chat_completions (self,input): 
        
        completion = self.azure_open_ai_client.chat.completions.create(
        model="gpt-35-turbo", # Replace with your model dpeloyment name.
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": input}
                ]
        )

        return completion.choices[0].message
    
    def create_embedding(self,embedd_input):
        embedding = self.azure_open_ai_client.embeddings.create (
            model="ada-embedding-v1", # Replace with your model deployment name
            input=embedd_input,
            encoding_format="float" 
            )

        return embedding

