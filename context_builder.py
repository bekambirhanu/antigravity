from typing import List, Dict
import json

class ContextBuilder:
    """Assembles optimal context from graph search results."""
    
    def __init__(self, max_tokens: int = 3000):
        self.max_tokens = max_tokens
    
    def build_context(self, 
                     primary_nodes: List[Dict], 
                     neighbor_nodes: List[Dict],
                     query: str) -> str:
        """Build a structured context string for the LLM."""
        
        # Organize by type and relevance
        context_parts = []
        
        # Add primary matches (most relevant)
        if primary_nodes:
            context_parts.append("## Directly Relevant Code")
            for node in primary_nodes[:5]:  # Top 5 most relevant
                context_parts.append(self._format_node(node, highlight=True))
        
        # Add related code (neighbors)
        if neighbor_nodes:
            context_parts.append("\n## Related Code")
            seen = set()
            for node in neighbor_nodes[:10]:  # Top 10 neighbors
                if node['id'] not in seen:
                    context_parts.append(self._format_node(node, highlight=False))
                    seen.add(node['id'])
        
        context = '\n'.join(context_parts)
        
        # Truncate if needed (simple token estimation: 1 token ≈ 0.75 words)
        if len(context.split()) > self.max_tokens * 0.75:
            context = self._truncate_context(context)
        
        return context
    
    def _format_node(self, node: Dict, highlight: bool = False) -> str:
        """Format a node for LLM consumption."""
        prefix = "→ " if highlight else "  "
        
        if node['type'] == 'function':
            return f"{prefix}Function `{node['name']}` in {node.get('file_path', 'unknown')}:\n" \
                   f"  {node.get('summary', node.get('content', '')[:200])}"
        
        elif node['type'] == 'class':
            return f"{prefix}Class `{node['name']}`:\n" \
                   f"  {node.get('summary', node.get('content', '')[:200])}"
        
        elif node['type'] == 'file':
            return f"{prefix}File `{node['name']}`:\n" \
                   f"  {node.get('summary', '')}"
        
        else:
            return f"{prefix}{node['type']}: {node.get('name', 'unknown')}\n" \
                   f"  {node.get('summary', node.get('content', '')[:200])}"
    
    def _truncate_context(self, context: str) -> str:
        """Intelligently truncate context to fit token limit."""
        lines = context.split('\n')
        truncated = []
        word_count = 0
        limit = int(self.max_tokens * 0.75)
        
        for line in lines:
            line_words = len(line.split())
            if word_count + line_words > limit:
                break
            truncated.append(line)
            word_count += line_words
        
        return '\n'.join(truncated)
    
    def create_prompt(self, context: str, query: str, model: str = "chatgpt") -> str:
        """Create an optimized prompt for the target LLM."""
        
        if model == "chatgpt":
            return f"""You are analyzing a Python project. Here is the relevant project context from a pre-indexed memory graph:

{context}

Based on the context above, please answer this question:
{query}

Be specific and reference the code shown above when relevant. If the context doesn't contain enough information, say so."""
        
        elif model == "claude":
            return f"""Project context (from memory graph):

{context}

Human: {query}

Assistant: Based on the project context provided, I'll answer your question:"""
        
        elif model == "local":
            return f"""### Project Context
{context}

### Question
{query}

### Answer
"""
        
        return f"Context:\n{context}\n\nQuery: {query}"