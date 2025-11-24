from abstract_class.embedding_model import EmbeddingModel
import logging
from typing import List
import numpy as np
import socket
import requests
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LlamacppEmbeddings(EmbeddingModel):
    """Generate emgeddings with Llama cpp server"""
    def __init__(self, host: str, port: int, batch_size: int, max_retries:int = 3):
        """
        Initialize llamacpp server

        Args:
            host: host where llamacpp server running
            port: port where llamacpp server running
        """

        self.host = host
        self.port = port
        self.headers = {"Content-Type": "application/json"}
        self.batch_size = batch_size
        self.url = f"http://{self.host}:{self.port}/embedding"
        self.max_retries = max_retries
        # if is_port_open(host, port):
        #     logger.info("Connection success for llama cpp server")
        # else:
        #     logger.info("Error connecting ")

    def _embed_batch(self, text: List[str]):
        """Creare batch wise embedding"""
        
        if not self.is_port_open():
            raise ConnectionError(f"Cannot connect to {self.host}:{self.port}")
        embeddings = []
        retries = 0
        while retries<=self.max_retries:
            try:
                response = requests.post(url=self.url, headers=self.headers, data=json.dumps({"content": text}))

                if response.status_code == 200:
                    data = response.json()
                    for item in data:
                        embeddings.extend(item["embedding"])
                    return embeddings
                elif response.status_code == 400 and "input is too large" in response.text.lower():
                        logger.warning(f"Batch is too larg. Retrying (attmemt {retries+1}/{self.max_retries})")
                        retries += 1
                else:
                    logger.error(f"Unexpected error: {response.status_code} - {response.text}")
                    break
            except requests.exceptions.RequestException as e:
                logger.error(f"Request failed (attemt {retries+1}/{self.max_retries}) : {e}")
                retries += 1

        raise RuntimeError("Failed to embed batch after retries")




    def embed_documents(self, texts) -> List[List[float]]:
        """Embed a list of documents in batches"""
        embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch_embeddings = self._embed_batch(texts[i:i + self.batch_size])
            embeddings.extend(batch_embeddings)
        return embeddings


    def embed_query(self, text):
        "Embed a single query"
        return self._embed_batch([text])[0]

    def get_embedding_dimension(self):
        "Get the dimention of the embedding"
        pass

    def is_port_open(self):
        """
        Checks if a given port on a host is open.
        Returns True if the port is open, False otherwise.
        """

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)  # Set a timeout for connection attempt

        try:
            sock.connect((self.host,self.port))
            return True
        except (socket.timeout, ConnectionRefusedError):
            return False
        finally:
            sock.close()
