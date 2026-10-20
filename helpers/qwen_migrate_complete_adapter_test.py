"""First-prefix migration provenance and preservation; no model parity claim."""
import hashlib,json,sqlite3,tarfile,tempfile,unittest
from pathlib import Path
from qwen_migrate_complete_adapter import *

class AdapterMigrationTests(unittest.TestCase):
    def fixture(self,root):
        before=root/'before';after=root/'after'
        with tarfile.open(Path(__file__).resolve().parent.parent/'artifacts/qwen-structural-compiler/integrated-factor-cache-sources-v5.tar.gz') as archive:
            archive.extractall(before,filter='data')
        before=before/'helpers';after.mkdir()
        for path in before.iterdir():
            if path.is_file():(after/path.name).write_bytes(path.read_bytes())
        for name in ARCHITECTURE_FILES[:2]:(after/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        old={'fixedContext':1,'checkpointConfigSha256':'fixed','generationOptions':{'seed':42},
            'architectureSourceHashes':{name:sha(before/name) for name in ARCHITECTURE_FILES},
            'numericalSchedules':{'fixedContext':1,'backend':'MLX Metal','lowererSourceHashes':{'qmm':'old'}}}
        new=json.loads(json.dumps(old));new['architectureSourceHashes']=source_proof(before,after)
        new['numericalSchedules']['lowererSourceHashes']['qmm']='new-unused-at-first-QKV'
        inputs={'kind':'contiguous-inputs','first':1,'count':5120}
        identity={'inputs':inputs,'compilerIdentity':{name:sha(before/name) for name in FILES},'provenance':old}
        coefficients=hashlib.sha256(b'weights').hexdigest()
        signature=hashlib.sha256(json.dumps({'inputs':inputs,'weights':coefficients,
            'source':sha(before/ARCHITECTURE_FILES[1]),'epsilon':1e-6,'fixedContext':1},sort_keys=True).encode()).hexdigest()
        source=root/'original.sqlite';db=sqlite3.connect(source)
        db.executescript('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT); CREATE TABLE producers(id INTEGER PRIMARY KEY,expression TEXT,structured TEXT); CREATE TABLE passes(id INTEGER PRIMARY KEY,event TEXT); CREATE TABLE stages(name TEXT PRIMARY KEY,signature TEXT,outputs TEXT);')
        db.execute('INSERT INTO metadata VALUES (?,?)',('provenance',json.dumps(identity)))
        db.execute('INSERT INTO producers VALUES (1,?,?)',('X1','{"kind":"input","name":"X1"}'))
        db.execute('INSERT INTO passes VALUES (1,?)',(b'preserved-event',))
        db.execute('INSERT INTO stages VALUES (?,?,?)',('rms:'+RMS_NAME+':N1:p0',signature,json.dumps(['X5121']*5120)))
        db.execute('INSERT INTO stages VALUES (?,?,?)',(QKV_NAME+':row:0','unchanged',json.dumps(['X5121'])))
        db.commit();db.close()
        return source,before,after,new,coefficients

    def test_only_rms_source_signature_changes_and_original_bytes_survive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source,before,after,new,coefficients=self.fixture(root)
            original=source.read_bytes();destination=root/'new.sqlite'
            report=migrate(source,destination,before,after,new,coefficients)
            self.assertEqual(source.read_bytes(),original)
            self.assertEqual(report['payloadSha256Before'],report['payloadSha256After'])
            self.assertEqual(report['stageCount'],2)
            self.assertFalse(report['stageOutputsChanged'])
            self.assertFalse(report['wholeModelParity'])
            db=sqlite3.connect(destination)
            self.assertEqual(db.execute('SELECT signature FROM stages WHERE name=?',(QKV_NAME+':row:0',)).fetchone()[0],'unchanged');db.close()

    def test_advanced_or_incompatible_snapshot_is_not_admitted(self):
        for damage in ('advanced','weights','core','context'):
            with tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);source,before,after,new,coefficients=self.fixture(root)
                if damage=='advanced':
                    db=sqlite3.connect(source);db.execute('INSERT INTO stages VALUES (?,?,?)',('later-layer','sig','["X5121"]'));db.commit();db.close()
                if damage=='weights':coefficients='changed'
                if damage=='core':(after/FILES[0]).write_text('changed')
                if damage=='context':new['fixedContext']=13
                original=source.read_bytes()
                with self.assertRaises(ValueError):migrate(source,root/'new.sqlite',before,after,new,coefficients)
                self.assertEqual(source.read_bytes(),original)

if __name__=='__main__':unittest.main()
