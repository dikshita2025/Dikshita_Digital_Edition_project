import open_ai
import numpy as np
import langchain_intergration
myopen_ai= open_ai.open_ai_integration(api_key="your api key",
                                        api_version="your api version ",
                                        azure_endpoint="your azure end point",
                                       model="gpt-35-turbo",
                                       embedding_model="text-embedding-3-large")

langchain_obj = langchain_intergration.langchain_intergrate()

def qanda():
    while(True): 
        user_input_query = input("enter your query- ")
        if user_input_query == "exit" or user_input_query == "stop":
            break 
        response = myopen_ai.chat_completions(user_input_query)
        print(response)
        print('\n')

def getembedded():
    while(True): 
        user_input_query = input("enter your string to get the embedded cvector")
        if user_input_query == "exit" or user_input_query == "stop":
            break 
        response = myopen_ai.create_embedding(user_input_query)
        embedding_vector = response.data[0].embedding
        #print(type(response))                  # openai.types.CreateEmbeddingResponse
        #print(type(response.data))            # list
        #print(type(response.data[0]))         # openai.types.Embedding
        print(type(embedding_vector))  # list or list[float]
        print(len(embedding_vector))   # should be 1536

        print('\n')

def getchunks():
    while(True): 
        user_input_query = input("enter your text input-")
        if user_input_query == "exit" or user_input_query == "stop":
            break 
        response = langchain_obj.make_chunks(user_input_query)
        print(response)
        print('\n')

getchunks()