import pickle
import os
from pathlib import Path
from rank_bm25 import BM25Okapi
import numpy as np
import uuid
from pyvi import ViTokenizer

class RRFRetriever:
    """Kết hợp Vector Search + BM25 sử dụng Reciprocal Rank Fusion (RRF)"""
    
    def __init__(self, model_embeddings, qdrant_client, index_dir="bm25_indexes", k=60):
        self.model_embeddings = model_embeddings
        self.client = qdrant_client
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(exist_ok=True)
        self.bm25_indexes = {}
        self.k = k  # RRF parameter (thường là 60)
    
    def _get_index_path(self, collection_name: str) -> Path:
        """Đường dẫn file BM25 index"""
        return self.index_dir / f"{collection_name}_bm25.pkl"
    
    def _tokenize_vietnamese(self, text: str) -> list:
        """Tokenize tiếng Việt sử dụng pyvi"""
        text = text.lower().strip()
        tokens = ViTokenizer.tokenize(text)
        word_tokens = tokens.split()
        return word_tokens
    
    def _save_index(self, collection_name: str, bm25_data: dict):
        """Lưu BM25 index và metadata offline"""
        index_path = self._get_index_path(collection_name)
        with open(index_path, 'wb') as f:
            pickle.dump(bm25_data, f)
        print(f"Đã lưu BM25 index: {index_path}")
    
    def _load_index(self, collection_name: str) -> dict:
        """Load BM25 index từ file"""
        index_path = self._get_index_path(collection_name)
        if index_path.exists():
            with open(index_path, 'rb') as f:
                bm25_data = pickle.load(f)
            print(f"Đã load BM25 index từ file: {index_path}")
            return bm25_data
        return None
    
    def build_and_save_index(self, collection_name: str, force_rebuild: bool = False):
        """Build BM25 index từ collection và lưu offline"""
        if not force_rebuild:
            cached_index = self._load_index(collection_name)
            if cached_index:
                self.bm25_indexes[collection_name] = cached_index
                return
        
        print(f"--- Xây dựng BM25 index cho collection: {collection_name} ---")
        
        # Lấy tất cả documents từ collection
        all_points = self.client.scroll(collection_name, limit=10000)[0]
        
        if not all_points:
            print(f"Collection {collection_name} không có documents")
            return
        
        # Chuẩn bị corpus và metadata
        corpus = []
        metadata_list = []
        
        for point in all_points:
            payload = point.payload or {}
            title = payload.get("title", "").strip()
            content = payload.get("content", "").strip()
            
            # Tokenize tiếng Việt
            full_text = f"{title} {content}"
            tokens = self._tokenize_vietnamese(full_text)
            
            corpus.append(tokens)
            metadata_list.append({
                'point_id': point.id,
                'title': title,
                'content': content,
            })
        
        # Xây dựng BM25
        bm25 = BM25Okapi(corpus)
        
        # Lưu index
        bm25_data = {
            'bm25': bm25,
            'metadata': metadata_list,
            'corpus': corpus
        }
        
        self.bm25_indexes[collection_name] = bm25_data
        self._save_index(collection_name, bm25_data)
        print(f"✅ BM25 index xây dựng xong: {len(corpus)} documents")
    
    def _bm25_search(self, question: str, collection_name: str, top_k: int) -> dict:
        """Tìm kiếm bằng BM25 sử dụng get_top_n"""
        if collection_name not in self.bm25_indexes:
            cached_index = self._load_index(collection_name)
            if cached_index:
                self.bm25_indexes[collection_name] = cached_index
            else:
                print(f"⚠️ Không tìm thấy BM25 index cho {collection_name}")
                return {}
        
        bm25_data = self.bm25_indexes[collection_name]
        bm25 = bm25_data['bm25']
        metadata_list = bm25_data['metadata']
        corpus = bm25_data['corpus']
        
        # Tokenize question tiếng Việt
        tokens = self._tokenize_vietnamese(question)
        
        # Sử dụng get_top_n để tìm kiếm 
        top_docs = bm25.get_top_n(tokens, corpus, n=top_k)
        
        bm25_results = {}
        for rank, doc in enumerate(top_docs, start=1):
            doc_index = corpus.index(doc)
            point_id = metadata_list[doc_index]['point_id']
            
            bm25_results[point_id] = {
                'rank': rank,
                'metadata': metadata_list[doc_index]
            }
        
        return bm25_results
    
    def _vector_search(self, question: str, collection_name: str, top_k: int) -> dict:
        """Tìm kiếm bằng Vector Embedding"""
        question_embedding = self.model_embeddings.encode(question).tolist()
        search_result = self.client.query_points(
            collection_name=collection_name,
            query=question_embedding,
            limit=top_k
        )
        
        vector_results = {}
        for rank, point in enumerate(search_result.points, start=1):
            vector_results[point.id] = {
                'rank': rank,
                'payload': point.payload,
                'score': point.score  # Giữ để debug
            }
        
        return vector_results
    
    def _reciprocal_rank_fusion(self, vector_results: dict, bm25_results: dict, top_k: int) -> list:
        """
        Kết hợp kết quả sử dụng Reciprocal Rank Fusion (RRF)
        RRF Score = 1 / (k + rank)
        Ưu điểm: Không cần normalize, không cần alpha parameter
        """
        rrf_scores = {}
        all_ids = set(vector_results.keys()) | set(bm25_results.keys())
        
        for point_id in all_ids:
            # Lấy rank từ mỗi hệ thống (nếu không có thì gán rank cao = điểm thấp)
            vector_rank = vector_results.get(point_id, {}).get('rank', float('inf'))
            bm25_rank = bm25_results.get(point_id, {}).get('rank', float('inf'))
            
            # Tính RRF score: 1/(k + rank)
            vector_rrf = 1 / (self.k + vector_rank) if vector_rank != float('inf') else 0
            bm25_rrf = 1 / (self.k + bm25_rank) if bm25_rank != float('inf') else 0
            
            # Tổng RRF score
            total_rrf = vector_rrf + bm25_rrf
            
            # Lấy payload từ nguồn nào có
            payload = vector_results.get(point_id, bm25_results.get(point_id, {})).get('payload')
            if not payload:
                metadata = bm25_results.get(point_id, {}).get('metadata', {})
                payload = {
                    'title': metadata.get('title', ''),
                    'content': metadata.get('content', '')
                }
            
            rrf_scores[point_id] = {
                'rrf_score': total_rrf,
                'vector_rank': vector_rank if vector_rank != float('inf') else '-',
                'bm25_rank': bm25_rank if bm25_rank != float('inf') else '-',
                'vector_rrf': vector_rrf,
                'bm25_rrf': bm25_rrf,
                'payload': payload
            }
        
        # Sort theo RRF score (descending)
        ranked = sorted(rrf_scores.items(), key=lambda x: x[1]['rrf_score'], reverse=True)
        return ranked[:top_k]
    
    
    def retrieve_ranked_list(self, question: str, collection_name: str, top_k: int = 10) -> list:
        """
        Thực hiện hybrid retrieval và trả về danh sách kết quả đã được xếp hạng.
        Hàm này dùng cho mục đích đánh giá (evaluation).
        """
        # 1. Vector Search (lấy nhiều hơn top_k để có không gian cho RRF)
        vector_results = self._vector_search(question, collection_name, top_k=top_k * 2)
        
        # 2. BM25 Search
        bm25_results = self._bm25_search(question, collection_name, top_k=top_k * 2)
        
        # 3. RRF Fusion
        ranked_results = self._reciprocal_rank_fusion(vector_results, bm25_results, top_k)
        
        # 4. Trả về danh sách đã xếp hạng (list of tuples: (point_id, result_dict))
        return ranked_results
    
    def retrieve_relevant_chunks_text(self, question: str, collection_name: str, top_k: int = 5) -> str:
        """Hybrid retrieval cho TEXT chunks sử dụng RRF"""
        print(f"--- Hybrid Retrieval (RRF) từ collection: {collection_name} ---")
        
        # 1. Vector Search
        vector_results = self._vector_search(question, collection_name, top_k=top_k * 2)
        
        # 2. BM25 Search
        bm25_results = self._bm25_search(question, collection_name, top_k=top_k * 2)
        
        # 3. RRF Fusion - Không cần normalize, không cần alpha
        ranked_results = self._reciprocal_rank_fusion(vector_results, bm25_results, top_k)
        
        # 4. Format output
        formatted_chunks = []
        for idx, (point_id, result) in enumerate(ranked_results, start=1):
            payload = result['payload']
            title = payload.get("title", "").strip()
            content = payload.get("content", "").strip()
            
            chunk_text = f"""### 📘 CHUNK {idx}
                **Tiêu đề:** {title if title else "Không có tiêu đề"}
                **RRF Score:** {result['rrf_score']:.4f} (Vector_rank={result['vector_rank']} | BM25_rank={result['bm25_rank']})

                **Nội dung:**
                {content}
            """
            formatted_chunks.append(chunk_text)
        
        context = "\n\n".join(formatted_chunks)
        return context
    
    def retrieve_relevant_chunks_image(self, question: str, collection_name: str, top_k: int = 3) -> str:
        """Hybrid retrieval cho IMAGE chunks sử dụng RRF"""
        print(f"--- Hybrid Retrieval (RRF) IMAGE từ collection: {collection_name} ---")
        
        # 1. Vector Search
        vector_results = self._vector_search(question, collection_name, top_k=top_k * 2)
        
        # 2. BM25 Search
        bm25_results = self._bm25_search(question, collection_name, top_k=top_k * 2)
        
        # 3. RRF Fusion
        ranked_results = self._reciprocal_rank_fusion(vector_results, bm25_results, top_k)
        
        # 4. Format output
        context = ""
        for idx, (point_id, result) in enumerate(ranked_results, start=1):
            payload = result['payload']
            metadata = payload.get('metadata', {})
            base64_img = metadata.get('base64', '')
            
            if base64_img:
                image_id = str(uuid.uuid4())
                context += (
                    f"[TÌM THẤY ẢNH {idx} - ID:{image_id}]\n"
                    f"Nguồn file: {metadata.get('source_file', 'Không rõ')}\n"
                    f"RRF Score: {result['rrf_score']:.4f} (Vector_rank={result['vector_rank']} | BM25_rank={result['bm25_rank']})\n"
                    f"{payload.get('title', '')}: {payload.get('content', 'Không có mô tả')}\n"
                    f"[[FULL_BASE64_DATA|ID:{image_id}|{base64_img}]]\n\n"
                )
        
        return context

