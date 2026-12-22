# Modified in 2026 as part of the CSE 597 context compaction research project.
# Copyright (c) 2025 MiroMind
# This source code is licensed under the Apache 2.0 License.

import argparse
import logging
import sys
import asyncio
import os

import requests
from fastmcp import FastMCP
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from markitdown import MarkItDown

logger = logging.getLogger("miroflow")

# Initialize FastMCP server
mcp = FastMCP("reading-mcp-server")


@mcp.tool()
async def convert_to_markdown(uri: str) -> str:
    """Convert a webpage or local resource to Markdown."""

    if not uri or not uri.strip():
        return "Error: URI parameter is required."

    valid_schemes = ("http:", "https:", "file:", "data:")

    if not uri.lower().startswith(valid_schemes):
        return "Error: Unsupported URI scheme."

    def convert():
        session = requests.Session()

        session.headers.update({
            "User-Agent": os.getenv(
                "MIRO_READER_USER_AGENT",
                "CSE597-Research-Agent/1.0"
            )
        })

        converter = MarkItDown(requests_session=session)
        result = converter.convert(uri)

        return result.text_content

    try:
        return await asyncio.to_thread(convert)

    except requests.exceptions.HTTPError as exc:
        status = (
            exc.response.status_code
            if exc.response is not None
            else "unknown"
        )

        return (
            f"Error: HTTP {status} while retrieving {uri}. "
            "Do not repeatedly retry an inaccessible URL."
        )

    except Exception as exc:
        logger.exception("Markdown conversion failed")
        return f"Error: Markdown conversion failed: {type(exc).__name__}: {exc}"

if __name__ == "__main__":
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Reading MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport method: 'stdio' or 'http' (default: stdio)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port to use when running with HTTP transport (default: 8080)",
    )
    parser.add_argument(
        "--path",
        type=str,
        default="/mcp",
        help="URL path to use when running with HTTP transport (default: /mcp)",
    )

    # Parse command line arguments
    args = parser.parse_args()

    # Run the server with the specified transport method
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        # For HTTP transport, include port and path options
        mcp.run(transport="streamable-http", port=args.port, path=args.path)
