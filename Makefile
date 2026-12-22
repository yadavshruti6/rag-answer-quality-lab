.PHONY: run test eval docker
run:
	python3 -m backend.app
test:
	python3 -m unittest discover -s tests -v
eval:
	python3 -c "import json;from backend.rag import Document,RagLab;docs=[Document(**d) for d in json.load(open('data/corpus.json'))];rows=[json.loads(l) for l in open('data/eval_dataset.jsonl')];print(json.dumps(RagLab(docs).run_dataset(rows)['summary'],indent=1))"
docker:
	docker compose up --build
