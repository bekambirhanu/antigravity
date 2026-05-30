#!/usr/bin/env python3
import sys
import click
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.progress import Progress
import time

from graph_engine import MemoryGraph
from code_parser import PythonParser
from embedder import Embedder
from context_builder import ContextBuilder
from llm_adapters import get_adapter

console = Console()

@click.group()
@click.version_option("0.1.0")
def cli():
    """agrav - Anti-gravity memory graph for LLM context optimization."""
    pass


@cli.command()
@click.argument('project_path', type=click.Path(exists=True))
@click.option('--force', is_flag=True, help='Force re-index even if unchanged')
def index(project_path: str, force: bool):
    """Index a Python project into the memory graph."""
    
    console.print(f"[bold cyan]🚀 agrav index[/] - Indexing {project_path}")
    
    graph = MemoryGraph()
    embedder = Embedder()
    
    project = Path(project_path)
    python_files = list(project.rglob("*.py"))
    
    if not python_files:
        console.print("[red]No Python files found![/]")
        return
    
    with Progress() as progress:
        task = progress.add_task("[cyan]Indexing files...", total=len(python_files))
        
        nodes_added = 0
        edges_added = 0
        
        for file_path in python_files:
            try:
                parser = PythonParser(str(file_path))
                
                # Skip if unchanged
                if not force and graph.is_file_indexed(str(file_path), parser.file_hash):
                    progress.advance(task)
                    continue
                
                # Extract nodes and edges
                nodes = parser.extract_nodes()
                edges = parser.extract_edges()
                
                # Generate embeddings and save nodes
                for node in nodes:
                    if node['type'] in ['function', 'class', 'file']:
                        node['embedding'] = embedder.embed_node(node)
                        graph.upsert_node(node['id'], node)
                        nodes_added += 1
                
                # Save edges
                for edge in edges:
                    graph.add_edge(
                        edge['source_id'],
                        edge['target_id'],
                        edge['relation_type'],
                        metadata=edge.get('metadata', {})
                    )
                    edges_added += 1
                
                # Mark as indexed
                graph.mark_file_indexed(str(file_path), parser.file_hash)
                
            except Exception as e:
                console.print(f"[red]Error parsing {file_path}: {e}[/]")
            
            progress.advance(task)
    
    # Show stats
    stats = graph.get_stats()
    console.print("\n[bold green]✓ Indexing complete![/]")
    
    table = Table(title="Memory Graph Stats")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Total Nodes", str(stats['total_nodes']))
    table.add_row("Total Edges", str(stats['total_edges']))
    table.add_row("Indexed Files", str(stats['indexed_files']))
    table.add_row("Nodes Added/Updated", str(nodes_added))
    table.add_row("Edges Added", str(edges_added))
    
    console.print(table)


@cli.command()
@click.argument('query')
@click.option('--model', default='chatgpt', help='LLM to use (chatgpt, claude, local)')
@click.option('--max-tokens', default=2000, help='Max tokens for context')
@click.option('--depth', default=1, help='Graph traversal depth')
@click.option('--top-k', default=5, help='Top similar nodes to retrieve')
def ask(query: str, model: str, max_tokens: int, depth: int, top_k: int):
    """Ask a question using the memory graph for context."""
    
    console.print(f"[bold cyan]🔍 agrav ask[/] - {query[:100]}...")
    
    # Load components
    graph = MemoryGraph()
    embedder = Embedder()
    builder = ContextBuilder(max_tokens=max_tokens)
    
    # Generate query embedding
    with console.status("[cyan]Searching memory graph..."):
        query_embedding = embedder.embed_text(query)
    
    # Search for relevant nodes
    relevant_nodes = graph.search_similar(query_embedding, top_k=top_k)
    
    if not relevant_nodes:
        console.print("[yellow]No relevant code found in memory graph. Try indexing first.[/]")
        return
    
    # Get neighbors
    all_neighbors = []
    for node in relevant_nodes:
        neighbors = graph.get_neighbors(node['id'], depth=depth)
        all_neighbors.extend(neighbors)
    
    # Build context
    context = builder.build_context(relevant_nodes, all_neighbors, query)
    
    # Show what we found
    console.print(f"\n[dim]Found {len(relevant_nodes)} relevant nodes and {len(all_neighbors)} related nodes[/]")
    console.print(f"[dim]Context size: ~{len(context.split())} words (~{len(context)//4} tokens)[/]\n")
    
    # Query LLM
    console.print("[bold]Context being sent to LLM:[/]")
    console.print(context[:500] + ("..." if len(context) > 500 else ""))
    
    prompt = builder.create_prompt(context, query, model)
    
    try:
        adapter = get_adapter(model)
        
        with console.status(f"[cyan]Querying {model}..."):
            start_time = time.time()
            response = adapter.query(prompt)
            elapsed = time.time() - start_time
        
        console.print(f"\n[bold green]Response ({model}, {elapsed:.1f}s):[/]")
        console.print(response)
        
        # Show token savings estimate
        full_context_words = len(context.split())
        saved_tokens = full_context_words // 4  # Rough estimate
        console.print(f"\n[dim]💾 Estimated token savings: ~{saved_tokens} tokens[/]")
        
    except Exception as e:
        console.print(f"[red]Error querying LLM: {e}[/]")
        console.print("\n[yellow]You can manually use this context:[/]")
        console.print(context)


@cli.command()
@click.argument('query')
@click.option('--top-k', default=5, help='Top similar nodes to retrieve')
def context(query: str, top_k: int):
    """Get optimized context without querying LLM (for manual use)."""
    
    graph = MemoryGraph()
    embedder = Embedder()
    builder = ContextBuilder()
    
    # Generate query embedding
    query_embedding = embedder.embed_text(query)
    
    # Search
    relevant_nodes = graph.search_similar(query_embedding, top_k=top_k)
    
    # Get neighbors
    all_neighbors = []
    for node in relevant_nodes:
        neighbors = graph.get_neighbors(node['id'], depth=1)
        all_neighbors.extend(neighbors)
    
    # Build and output context
    context = builder.build_context(relevant_nodes, all_neighbors, query)
    
    console.print(context)
    console.print(f"\n[dim]Copy this context and paste it before your question in any LLM.[/]")


@cli.command()
def stats():
    """Show memory graph statistics."""
    graph = MemoryGraph()
    stats = graph.get_stats()
    
    table = Table(title="Memory Graph Statistics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Total Nodes", str(stats['total_nodes']))
    table.add_row("Total Edges", str(stats['total_edges']))
    table.add_row("Indexed Files", str(stats['indexed_files']))
    
    for node_type, count in stats['node_types'].items():
        table.add_row(f"  {node_type}", str(count))
    
    console.print(table)


@cli.command()
def serve():
    """Start API server (future feature)."""
    console.print("[yellow]API server not yet implemented. Coming soon![/]")


if __name__ == '__main__':
    cli()