"""Smoke-test a real configured LLM using synthetic data only (no uploaded documents)."""
import argparse, json
from tz_agent.llm import LLM, LLMError
p=argparse.ArgumentParser();p.add_argument('--allow-cloud',action='store_true',help='Explicitly permit configured cloud routes for this synthetic check');a=p.parse_args()
llm=LLM(local_only=not a.allow_cloud)
try:
    if not llm.enabled:raise LLMError('No configured permitted model. Check .env and Ollama.')
    result=llm.chat_json('Return a JSON object with exactly one key ok and boolean true.','Synthetic connectivity test. No document.')
    if not isinstance(result,dict) or result.get('ok') is not True:raise LLMError('Unexpected JSON response')
    print('PASS: actual model returned expected JSON');print(json.dumps(llm.events,ensure_ascii=False,indent=2))
except LLMError as e:
    print('FAIL:',e);print(json.dumps(llm.events,ensure_ascii=False,indent=2));raise SystemExit(1)
finally:llm.close()
