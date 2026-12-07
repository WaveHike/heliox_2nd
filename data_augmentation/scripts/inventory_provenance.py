"""Entry for the existing parent Provenance launcher; no model execution."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_preparation.dataset_config import load_experiment
from data_preparation.inventory_batches import inventory, jsonlines


def main():
    if not os.environ.get('PROVENANCE_EXECUTION') or not os.environ.get('PROVENANCE_OUTPUT'):
        raise RuntimeError('Run through the existing python -m provenance launcher')
    from provenance.runtime import asset, event
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',required=True)
    args=p.parse_args()
    exp=load_experiment(args.experiment)
    output=Path(os.environ['PROVENANCE_OUTPUT'])/'01_inventory'
    report=inventory(exp,output)
    parents=[]
    for path,sha in report['source_fingerprints'].items():
        parents.append(asset('dataset_metadata','input',path,expected_sha256=sha))
    for row in jsonlines(output/'inventory.jsonl'):
        parents.append(asset('source_audio','input',row['audio'],expected_sha256=row.get('sha256'),
            metadata={k:row.get(k) for k in ['dataset_id','original_id','condition_id','gas_profile_id','gas_profile_sha256']}))
    for path in sorted(output.iterdir()):
        asset('inventory_artifact','output',path,parents=parents)
    event('inventory_complete',datasets=list(exp['datasets']),training_release='blocked_pending_split_identity_and_review')


if __name__=='__main__': main()
