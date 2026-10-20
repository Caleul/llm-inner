"""Compiler-state preservation and rejection of producer source mutations."""
import hashlib,json,sqlite3,tarfile,tempfile,unittest
from pathlib import Path
from qwen_resume_native_emission import copy_state
from qwen_migrate_identical_reuse import FILES

class NativeEmissionResumeTests(unittest.TestCase):
    def test_preserve_payload_and_reject_changed_model_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old=root/'old';new=root/'new'
            base=Path(__file__).resolve().parents[1]/'artifacts/qwen-structural-compiler'
            with tarfile.open(base/'integrated-atom-restoration-sources-v9.tar.gz') as stream:stream.extractall(old,filter='data')
            with tarfile.open(base/'integrated-bf16-correction-sources-v10.tar.gz') as stream:stream.extractall(new,filter='data')
            manifest=json.loads((new/'native-emission-transition-manifest.json').read_text())
            source=root/'original.sqlite';db=sqlite3.connect(source)
            db.executescript('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);CREATE TABLE producers(id INTEGER PRIMARY KEY,expression TEXT,structured TEXT);CREATE TABLE stages(name TEXT,signature TEXT,outputs TEXT);CREATE TABLE passes(id INTEGER PRIMARY KEY,event TEXT);')
            identity={name:hashlib.sha256((old/'helpers'/name).read_bytes()).hexdigest() for name in FILES}
            provenance=json.dumps({'compilerIdentity':identity,'testFixture':True})
            db.execute('INSERT INTO metadata VALUES (?,?)',('provenance',provenance));db.execute('INSERT INTO producers VALUES (1,?,?)',('R32(X1)','{"kind":"fixture"}'));db.execute('INSERT INTO stages VALUES (?,?,?)',('stage','signature','["X2"]'));db.execute('INSERT INTO passes VALUES (1,?)',(b'opaque encoded pass',));db.commit();db.close()
            original=source.read_bytes();destination=root/'resumed.sqlite'
            report=copy_state(source,destination,old/'helpers',new/'helpers',manifest)
            self.assertEqual(source.read_bytes(),original);self.assertEqual(report['payloadSha256Before'],report['payloadSha256After']);self.assertFalse(report['compilerProvenanceChanged'])
            with sqlite3.connect(destination) as db:self.assertEqual(db.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0],provenance)
            changed=new/'helpers/qwen_complete_architecture.py';changed.write_bytes(changed.read_bytes()+b'\n# changed\n')
            with self.assertRaisesRegex(ValueError,'Candidate source identity changed'):copy_state(source,root/'rejected.sqlite',old/'helpers',new/'helpers',manifest)
            manifest['candidate'][changed.name]=hashlib.sha256(changed.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'Producer-generating source changed'):copy_state(source,root/'rejected.sqlite',old/'helpers',new/'helpers',manifest)
            self.assertFalse((root/'rejected.sqlite').exists());self.assertEqual(source.read_bytes(),original)

if __name__=='__main__':unittest.main()
