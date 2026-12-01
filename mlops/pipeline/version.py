"""Print the dataset version name: ds-<YYYYMMDD>-<first 8 of the DVC md5 of datasets/raw>[-p<pipeline_rev>].
pipeline_rev (params.yaml) is bumped when the processing changes on the same raw data."""
import os, yaml
from common import RAW, jload

md5 = yaml.safe_load(open("datasets/raw.dvc"))["outs"][0]["md5"].split(".")[0]
rev = int(os.environ.get("PIPELINE_REV") or (yaml.safe_load(open("params.yaml")) or {}).get("pipeline_rev") or 1)
print(f"ds-{jload(RAW / 'INGEST.json')['date'].replace('-', '')}-{md5[:8]}" + (f"-p{rev}" if rev > 1 else ""))
