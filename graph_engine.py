import sqlite3
import json
import hashlib
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple

class MemoryGraph:
    """The heart of agrav - persistent project memory."""
    
    def __init__(self, db_path: str = "agrav_memory.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA journal_mode=WAL")  # Faster writes
        self._init_tables()
    
    def _init_tables(self):
        """Create the graph schema."""
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS nodes (
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL,          -- 'function', 'class', 'file', 'module'
                name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                line_start INTEGER,
                line_end INTEGER,
                content TEXT,                -- Actual code snippet
                summary TEXT,                -- LLM-generated summary (optional)
                embedding BLOB,              -- Dense vector for semantic search
                metadata TEXT,               -- JSON: {decorators, docstring, etc.}
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE TABLE IF NOT EXISTS edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation_type TEXT NOT NULL, -- 'imports', 'calls', 'inherits', 'uses'
                weight REAL DEFAULT 1.0,
                metadata TEXT,               -- JSON: {line_number, context}
                FOREIGN KEY(source_id) REFERENCES nodes(id),
                FOREIGN KEY(target_id) REFERENCES nodes(id)
            );
            
            CREATE TABLE IF NOT EXISTS file_hashes (
                file_path TEXT PRIMARY KEY,
                hash TEXT NOT NULL,
                last_indexed TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            
            CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(type);
            CREATE INDEX IF NOT EXISTS idx_nodes_file ON nodes(file_path);
            CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
            CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
        """)
        self.conn.commit()
    
    def upsert_node(self, node_id: str, node_data: dict):
        """Insert or update a node in the graph."""
        node_data['updated_at'] = datetime.now().isoformat()
        
        # Convert embedding to bytes if numpy array
        if 'embedding' in node_data and isinstance(node_data['embedding'], np.ndarray):
            node_data['embedding'] = node_data['embedding'].tobytes()
        
        # Serialize metadata
        if 'metadata' in node_data and isinstance(node_data['metadata'], dict):
            node_data['metadata'] = json.dumps(node_data['metadata'])
        
        columns = ', '.join(node_data.keys())
        placeholders = ', '.join(['?' for _ in node_data])
        
        self.conn.execute(
            f"""INSERT OR REPLACE INTO nodes ({columns}) 
                VALUES ({placeholders})""",
            list(node_data.values())
        )
        self.conn.commit()
    
    def add_edge(self, source_id: str, target_id: str, relation_type: str, 
                 weight: float = 1.0, metadata: dict = None):
        """Create a relationship between nodes."""
        self.conn.execute(
            """INSERT OR IGNORE INTO edges 
               (source_id, target_id, relation_type, weight, metadata)
               VALUES (?, ?, ?, ?, ?)""",
            (source_id, target_id, relation_type, weight, 
             json.dumps(metadata) if metadata else None)
        )
        self.conn.commit()
    
    def is_file_indexed(self, file_path: str, current_hash: str) -> bool:
        """Check if file needs re-indexing."""
        result = self.conn.execute(
            "SELECT hash FROM file_hashes WHERE file_path = ?",
            (file_path,)
        ).fetchone()
        return result and result[0] == current_hash
    
    def mark_file_indexed(self, file_path: str, file_hash: str):
        """Update file hash after indexing."""
        self.conn.execute(
            """INSERT OR REPLACE INTO file_hashes (file_path, hash, last_indexed)
               VALUES (?, ?, ?)""",
            (file_path, file_hash, datetime.now().isoformat())
        )
        self.conn.commit()
    
    def search_similar(self, embedding: np.ndarray, top_k: int = 10) -> List[Dict]:
        """Find nodes similar to query embedding using cosine similarity."""
        cursor = self.conn.execute(
            "SELECT id, type, name, content, summary, embedding, metadata FROM nodes"
        )
        
        results = []
        for row in cursor:
            node_embedding = np.frombuffer(row[5], dtype=np.float32)
            similarity = np.dot(embedding, node_embedding) / (
                np.linalg.norm(embedding) * np.linalg.norm(node_embedding)
            )
            results.append({
                'id': row[0],
                'type': row[1],
                'name': row[2],
                'content': row[3],
                'summary': row[4],
                'metadata': json.loads(row[6]) if row[6] else {},
                'similarity': float(similarity)
            })
        
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results[:top_k]
    
    def get_neighbors(self, node_id: str, depth: int = 1) -> List[Dict]:
        """Traverse graph edges to find related nodes."""
        if depth == 0:
            return []
        
        neighbors = []
        current_layer = {node_id}
        
        for _ in range(depth):
            next_layer = set()
            for nid in current_layer:
                # Get outgoing edges
                cursor = self.conn.execute(
                    """SELECT e.target_id, e.relation_type, n.type, n.name, n.content, n.summary
                       FROM edges e
                       JOIN nodes n ON e.target_id = n.id
                       WHERE e.source_id = ?""",
                    (nid,)
                )
                for row in cursor:
                    neighbors.append({
                        'id': row[0],
                        'relation': row[1],
                        'type': row[2],
                        'name': row[3],
                        'content': row[4],
                        'summary': row[5]
                    })
                    next_layer.add(row[0])
                
                # Get incoming edges
                cursor = self.conn.execute(
                    """SELECT e.source_id, e.relation_type, n.type, n.name, n.content, n.summary
                       FROM edges e
                       JOIN nodes n ON e.source_id = n.id
                       WHERE e.target_id = ?""",
                    (nid,)
                )
                for row in cursor:
                    neighbors.append({
                        'id': row[0],
                        'relation': f"inverse_{row[1]}",
                        'type': row[2],
                        'name': row[3],
                        'content': row[4],
                        'summary': row[5]
                    })
                    next_layer.add(row[0])
            
            current_layer = next_layer
        
        return neighbors
    
    def get_stats(self) -> Dict:
        """Get graph statistics."""
        node_count = self.conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        edge_count = self.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
        file_count = self.conn.execute("SELECT COUNT(*) FROM file_hashes").fetchone()[0]
        
        node_types = self.conn.execute(
            "SELECT type, COUNT(*) FROM nodes GROUP BY type"
        ).fetchall()
        
        return {
            'total_nodes': node_count,
            'total_edges': edge_count,
            'indexed_files': file_count,
            'node_types': dict(node_types)
        }