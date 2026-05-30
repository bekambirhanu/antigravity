import ast
import hashlib
from pathlib import Path
from typing import List, Dict, Generator

class PythonParser:
    """Parses Python code into nodes and edges for the memory graph."""
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.file_content = Path(file_path).read_text()
        self.tree = ast.parse(self.file_content)
        self.file_hash = hashlib.md5(self.file_content.encode()).hexdigest()
    
    def extract_nodes(self) -> List[Dict]:
        """Extract all code entities as graph nodes."""
        nodes = []
        
        # File node (container)
        file_id = self._make_id('file', self.file_path)
        nodes.append({
            'id': file_id,
            'type': 'file',
            'name': Path(self.file_path).name,
            'file_path': self.file_path,
            'line_start': 0,
            'line_end': len(self.file_content.splitlines()),
            'content': self.file_content[:500],  # First 500 chars for context
            'summary': self._summarize_file(),
            'metadata': {
                'total_lines': len(self.file_content.splitlines()),
                'hash': self.file_hash
            }
        })
        
        # Walk AST for classes and functions
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ClassDef):
                class_node = self._extract_class(node)
                nodes.append(class_node)
                
                # Add relationship to file
                nodes.append({
                    'id': self._make_id('edge', file_id, class_node['id'], 'contains'),
                    'source_id': file_id,
                    'target_id': class_node['id'],
                    'relation_type': 'contains'
                })
                
            elif isinstance(node, ast.FunctionDef):
                func_node = self._extract_function(node)
                nodes.append(func_node)
                
                # Determine parent (class or file)
                parent = self._find_parent(node)
                parent_id = self._make_id('class', parent.name) if parent else file_id
                
                nodes.append({
                    'id': self._make_id('edge', parent_id, func_node['id'], 'contains'),
                    'source_id': parent_id,
                    'target_id': func_node['id'],
                    'relation_type': 'contains'
                })
        
        return nodes
    
    def extract_edges(self) -> List[Dict]:
        """Extract relationships between nodes (imports, calls, etc.)."""
        edges = []
        
        for node in ast.walk(self.tree):
            # Import relationships
            if isinstance(node, ast.Import):
                for alias in node.names:
                    edges.append({
                        'source_id': self._make_id('file', self.file_path),
                        'target_id': self._make_id('module', alias.name),
                        'relation_type': 'imports',
                        'metadata': {'import_name': alias.name}
                    })
            
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ''
                for alias in node.names:
                    edges.append({
                        'source_id': self._make_id('file', self.file_path),
                        'target_id': self._make_id('module', f"{module}.{alias.name}"),
                        'relation_type': 'imports',
                        'metadata': {'import_name': f"{module}.{alias.name}"}
                    })
            
            # Function/method calls (simplified)
            elif isinstance(node, ast.Call):
                called_name = self._get_call_name(node.func)
                if called_name:
                    parent_func = self._find_parent_function(node)
                    if parent_func:
                        edges.append({
                            'source_id': self._make_id('function', parent_func.name),
                            'target_id': self._make_id('function', called_name),
                            'relation_type': 'calls',
                            'metadata': {'line': node.lineno}
                        })
        
        return edges
    
    def _extract_function(self, node: ast.FunctionDef) -> Dict:
        """Extract function metadata."""
        func_id = self._make_id('function', node.name)
        source_lines = self.file_content.splitlines()
        
        # Get function source code
        func_source = '\n'.join(
            source_lines[node.lineno-1:node.end_lineno]
        ) if node.end_lineno else source_lines[node.lineno-1]
        
        # Get docstring
        docstring = ast.get_docstring(node) or ""
        
        # Get decorators
        decorators = [
            self._get_decorator_name(d) for d in node.decorator_list
        ]
        
        return {
            'id': func_id,
            'type': 'function',
            'name': node.name,
            'file_path': self.file_path,
            'line_start': node.lineno,
            'line_end': node.end_lineno or node.lineno,
            'content': func_source,
            'summary': f"Function {node.name}: {docstring[:200]}",
            'metadata': {
                'decorators': decorators,
                'docstring': docstring,
                'args': [arg.arg for arg in node.args.args],
                'returns': self._get_return_annotation(node)
            }
        }
    
    def _extract_class(self, node: ast.ClassDef) -> Dict:
        """Extract class metadata."""
        class_id = self._make_id('class', node.name)
        source_lines = self.file_content.splitlines()
        
        class_source = '\n'.join(
            source_lines[node.lineno-1:node.end_lineno]
        ) if node.end_lineno else source_lines[node.lineno-1]
        
        docstring = ast.get_docstring(node) or ""
        
        # Get base classes
        bases = [self._get_base_name(b) for b in node.bases]
        
        return {
            'id': class_id,
            'type': 'class',
            'name': node.name,
            'file_path': self.file_path,
            'line_start': node.lineno,
            'line_end': node.end_lineno or node.lineno,
            'content': class_source,
            'summary': f"Class {node.name}: {docstring[:200]}",
            'metadata': {
                'docstring': docstring,
                'bases': bases,
                'decorators': [self._get_decorator_name(d) for d in node.decorator_list]
            }
        }
    
    def _make_id(self, prefix: str, name: str) -> str:
        """Generate consistent node IDs."""
        return f"{prefix}:{name}:{self.file_path}"
    
    def _get_call_name(self, func_node) -> str:
        """Extract the name of a called function."""
        if isinstance(func_node, ast.Name):
            return func_node.id
        elif isinstance(func_node, ast.Attribute):
            return func_node.attr
        return ""
    
    def _get_decorator_name(self, decorator) -> str:
        """Extract decorator name."""
        if isinstance(decorator, ast.Name):
            return decorator.id
        elif isinstance(decorator, ast.Call):
            return self._get_call_name(decorator.func)
        return "unknown"
    
    def _get_base_name(self, base) -> str:
        """Extract base class name."""
        if isinstance(base, ast.Name):
            return base.id
        elif isinstance(base, ast.Attribute):
            return base.attr
        return "unknown"
    
    def _get_return_annotation(self, node: ast.FunctionDef) -> str:
        """Extract return type annotation."""
        if node.returns:
            if isinstance(node.returns, ast.Name):
                return node.returns.id
            elif isinstance(node.returns, ast.Constant):
                return str(node.returns.value)
        return "unknown"
    
    def _find_parent(self, node) -> ast.ClassDef:
        """Find the parent class of a function."""
        for parent in ast.walk(self.tree):
            if isinstance(parent, ast.ClassDef):
                for child in ast.walk(parent):
                    if child is node:
                        return parent
        return None
    
    def _find_parent_function(self, node) -> ast.FunctionDef:
        """Find the parent function of an AST node."""
        for parent in ast.walk(self.tree):
            if isinstance(parent, ast.FunctionDef):
                for child in ast.walk(parent):
                    if child is node:
                        return parent
        return None
    
    def _summarize_file(self) -> str:
        """Create a brief file summary."""
        classes = [n.name for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef)]
        functions = [n.name for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)]
        
        summary = f"File: {Path(self.file_path).name}"
        if classes:
            summary += f" | Classes: {', '.join(classes[:5])}"
        if functions:
            summary += f" | Functions: {', '.join(functions[:5])}"
        return summary