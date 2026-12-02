import os
import json
from pathlib import Path

import numpy as np

from sentence_transformers import SentenceTransformer
from openai import OpenAI


class Auditor:

    def __init__(self):

        self.data = json.loads(
            Path('data/annotations.json').read_text(
                encoding='utf-8'
            )
        )

        self.metrics = json.loads(
            Path('logs/training_metrics.json').read_text(
                encoding='utf-8'
            )
        )

        # Load Additional Project Reports

        self.reports = {}

        report_names = [
            'training_summary',
            'test_evaluation',
            'dataset_split',
            'threshold_optimization',
            'dataset_validation'
        ]

        for name in report_names:

            path = Path('logs') / (name + '.json')

            if path.exists():

                self.reports[name] = json.loads(
                    path.read_text(encoding='utf-8')
                )

        # Gemini API Configuration

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:

            raise RuntimeError(
                "GEMINI_API_KEY is not configured."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=(
                "https://generativelanguage.googleapis.com/"
                "v1beta/openai/"
            )
        )

        # RAG Document Chunking

        self.chunks = []

        for key in [
            'images',
            'annotations',
            'categories'
        ]:

            rows = self.data[key]

            for i in range(0, len(rows), 8):

                self.chunks.append(
                    f'{key} rows {i}:{i+8}: '
                    + json.dumps(rows[i:i+8])
                )

        # Training Metrics Chunks

        for row in self.metrics:

            self.chunks.append(
                'Training: ' + json.dumps(row)
            )

        # Additional Report Chunks

        for name, report in self.reports.items():

            for key, value in report.items():

                self.chunks.append(
                    f'{name} {key}: '
                    + json.dumps(value)
                )

        # Embedding Model

        self.encoder = SentenceTransformer(
            'sentence-transformers/all-MiniLM-L6-v2'
        )

        # NumPy Vector Store

        self.vectors = self.encoder.encode(
            self.chunks,
            normalize_embeddings=True
        )

        print(
            "RAG Vector Store Created Successfully!"
        )

        print(
            "Total Chunks:",
            len(self.chunks)
        )

        print(
            "Additional Reports:",
            list(self.reports.keys())
        )


    # ========================================================
    # Python Tool 1 - Bounding Box Area Statistics
    # ========================================================

    def area_stats(self, threshold=100):

        areas = [
            a['bbox'][2] * a['bbox'][3]
            for a in self.data['annotations']
        ]

        return {
            'count': len(areas),

            'mean': (
                float(np.mean(areas))
                if areas else None
            ),

            'min': min(
                areas,
                default=None
            ),

            'max': max(
                areas,
                default=None
            ),

            'below_threshold': sum(
                a < threshold
                for a in areas
            ),

            'threshold_px2': threshold
        }


    # ========================================================
    # Python Tool 2 - Dataset Counts
    # ========================================================

    def dataset_counts(self):

        counts = {

            c['name']: sum(

                a['category_id'] == c['id']

                for a in self.data['annotations']

            )

            for c in self.data['categories']

        }

        return {

            'images': len(
                self.data['images']
            ),

            'annotations': len(
                self.data['annotations']
            ),

            'classes': counts,

            'unannotated_images': len(

                set(
                    i['id']
                    for i in self.data['images']
                )

                -

                set(
                    a['image_id']
                    for a in self.data['annotations']
                )

            )
        }


    # ========================================================
    # Semantic Search and Agentic RAG
    # ========================================================

    def ask(self, question):

        # Generate Query Embedding

        query = self.encoder.encode(
            question,
            normalize_embeddings=True
        )

        # Cosine Similarity Search

        indices = np.argsort(
            self.vectors @ query
        )[-5:][::-1]

        context = '\n'.join(

            f'Chunk {i}: {self.chunks[i]}'

            for i in indices

        )

        # Include Final Evaluation Evidence

        test = self.reports.get(
            'test_evaluation',
            {}
        )

        summary = self.reports.get(
            'training_summary',
            {}
        )

        context += (
            '\nFinal test metrics '
            '(baseline confidence threshold): '
            + json.dumps({
                k: v
                for k, v in test.items()
                if k != 'test_ids'
            })
        )

        context += (
            '\nTraining summary: '
            + json.dumps({
                k: v
                for k, v in summary.items()
                if k != 'test_metrics'
            })
        )

        # Python Tool Definitions

        tools = [

            {
                'type': 'function',

                'function': {

                    'name': 'area_stats',

                    'description': (
                        'Compute bounding box area '
                        'statistics and count small boxes'
                    ),

                    'parameters': {

                        'type': 'object',

                        'properties': {

                            'threshold': {
                                'type': 'number'
                            }

                        },

                        'required': ['threshold']
                    }
                }
            },

            {
                'type': 'function',

                'function': {

                    'name': 'dataset_counts',

                    'description': (
                        'Compute exact dataset '
                        'and class counts'
                    ),

                    'parameters': {

                        'type': 'object',

                        'properties': {}
                    }
                }
            }
        ]

        # Gemini Model Configuration

        model = os.getenv(
            'AUDITOR_MODEL',
            'gemini-3.5-flash-lite'
        )

        messages = [

            {
                'role': 'system',

                'content': (

                    'Audit only supplied dataset evidence. '

                    'Cite retrieved chunk numbers, '
                    'named reports or tool results. '

                    'Always use tools for exact '
                    'dataset-wide statistics. '

                    'Do not invent values. '

                    'Distinguish training, validation '
                    'and held-out test metrics. '

                    'Do not describe sanity test results '
                    'as unseen-image accuracy. '

                    'Explain limitations when relevant.'

                )
            },

            {
                'role': 'user',

                'content': (
                    question
                    + '\nRetrieved evidence:\n'
                    + context
                )
            }
        ]

        trace = []

        # Agentic Tool Calling Loop

        for _ in range(5):

            response = self.client.chat.completions.create(

                model=model,

                messages=messages,

                tools=tools
            )

            msg = response.choices[0].message

            if not msg.tool_calls:

                return {

                    'answer': msg.content,

                    'tools': trace,

                    'retrieved_chunks': indices.tolist()
                }

            messages.append(

                msg.model_dump(
                    exclude_none=True
                )

            )

            # Execute Requested Python Tools

            for call in msg.tool_calls:

                args = json.loads(
                    call.function.arguments
                )

                fn = {

                    'area_stats': self.area_stats,

                    'dataset_counts': self.dataset_counts

                }[call.function.name]

                result = fn(**args)

                trace.append({

                    'tool': call.function.name,

                    'arguments': args,

                    'result': result

                })

                messages.append({

                    'role': 'tool',

                    'tool_call_id': call.id,

                    'content': json.dumps(result)

                })

        raise RuntimeError(
            'Tool call limit reached'
        )


# ============================================================
# End-to-End Demonstration
# ============================================================

if __name__ == '__main__':

    auditor = Auditor()

    questions = [

        'How many bounding boxes have area '
        'below 1000 square pixels?',

        'What are the exact image and class counts?',

        'Summarize the training and validation '
        'loss across all epochs.',

        'Report the held-out test precision, recall, '
        'F1 and mAP, including limitations.'

    ]

    results = []

    for q in questions:

        print('\nQuestion:', q)

        result = {

            'question': q,

            **auditor.ask(q)

        }

        results.append(result)

        print(
            json.dumps(
                result,
                indent=2
            )
        )

    # Save Actual Demonstration Results

    Path('logs').mkdir(
        exist_ok=True
    )

    Path('logs/auditor_demo.json').write_text(

        json.dumps(
            results,
            indent=2
        ),

        encoding='utf-8'
    )

    print(
        "\nLLM Auditor Completed Successfully!"
    )

    print(
        "Demo saved to logs/auditor_demo.json"
    )