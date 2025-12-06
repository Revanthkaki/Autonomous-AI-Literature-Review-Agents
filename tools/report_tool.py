import os
from crewai.tools import BaseTool

class ReportWriteTool(BaseTool):
    name: str = "ReportWriteTool"
    description: str = "Writes the final markdown report to a file named 'final_report.md' in the 'output' directory."

    def _run(self, content: str) -> str:
        """
        Writes the given content to a markdown file.
        The input 'content' is expected to be a single string 
        containing the full markdown report.
        """
        output_dir = "output"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        filepath = os.path.join(output_dir, "final_report.md")
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            return f"Successfully wrote the report to {filepath}. You have completed your final task."
        except Exception as e:
            return f"Error writing file: {e}. Please retry."