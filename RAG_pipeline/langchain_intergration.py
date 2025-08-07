from langchain.text_splitter import RecursiveCharacterTextSplitter

class langchain_intergrate:
    def __init__(self):
        pass
    def make_chunks(self,input):
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        chunks = text_splitter.split_text(input) 
        return chunks