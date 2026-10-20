import json,sqlite3,tarfile,tempfile,unittest
from pathlib import Path
from qwen_migrate_factor_cache import identities,migrate,FILES

class CasCacheMigrationTests(unittest.TestCase):
    def test_exact_source_gate_and_database_payload_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);before=root/'old';after=root/'new';before.mkdir();after.mkdir()
            archive=Path(__file__).resolve().parents[1]/'artifacts/qwen-structural-compiler/integrated-cas-cache-sources-v4.tar.gz'
            with tarfile.open(archive) as stream:
                for name in FILES:
                    raw=stream.extractfile('helpers/'+name).read();(before/name).write_bytes(raw);(after/name).write_bytes(raw)
            candidate_archive=archive.with_name('integrated-factor-cache-sources-v5.tar.gz')
            with tarfile.open(candidate_archive) as stream:
                (after/'direct_sympy_strings.py').write_bytes(stream.extractfile('helpers/direct_sympy_strings.py').read())
            old,new=identities(before,after);source=root/'old.sqlite';db=sqlite3.connect(source)
            db.executescript('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);CREATE TABLE producers(id INTEGER PRIMARY KEY,expression TEXT,structured TEXT);CREATE TABLE stages(name TEXT,signature TEXT,outputs TEXT);CREATE TABLE passes(id INTEGER PRIMARY KEY,event TEXT);')
            db.execute('INSERT INTO metadata VALUES (?,?)',('provenance',json.dumps({'compilerIdentity':old})))
            db.execute('INSERT INTO producers VALUES (1,?,?)',('R32(X1)','{"kind":"fixture"}'))
            db.execute('INSERT INTO stages VALUES (?,?,?)',('stage','signature','["X2"]'))
            db.execute('INSERT INTO passes VALUES (1,?)',(b'opaque encoded pass',));db.commit();db.close();original=source.read_bytes()
            report=migrate(source,root/'new.sqlite',before,after)
            self.assertEqual(source.read_bytes(),original);self.assertEqual(report['payloadSha256Before'],report['payloadSha256After'])
            self.assertEqual(report['verifiedCounts'],{'producers':1,'stages':1,'passes':1})
            (after/'qwen_compile_store.py').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Other compiler source'):identities(before,after)

if __name__=='__main__':unittest.main()
