import ast,json,sqlite3,tarfile,tempfile,unittest
from pathlib import Path
from qwen_migrate_pass_storage import identities,migrate,FILES
from qwen_compile_store import decode_pass_event

class PassMigrationTests(unittest.TestCase):
    def test_only_codec_change_and_original_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);before=root/'old';after=root/'new';before.mkdir();after.mkdir()
            archive=Path(__file__).resolve().parents[1]/'artifacts/qwen-structural-compiler/integrated-full-compiler-sources-v2.tar.gz'
            with tarfile.open(archive) as stream:
                for name in FILES:
                    raw=stream.extractfile('helpers/'+name).read();(before/name).write_bytes(raw);(after/name).write_bytes(raw)
            current=ast.parse(Path(__file__).with_name('qwen_compile_store.py').read_text())
            additions=[n for n in current.body if isinstance(n,ast.FunctionDef) and n.name in ('encode_pass_event','decode_pass_event')]
            cls=next(n for n in current.body if isinstance(n,ast.ClassDef) and n.name=='CompileStore')
            reader=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='pass_events')
            path=after/FILES[0];text=path.read_text().replace("(json.dumps(event,separators=(',',':')),)","(encode_pass_event(event),)")
            tree=ast.parse(text);tree.body.extend(ast.parse("import zlib\nPASS_ENCODING=b'QWEN_PASS_Z1\\0'").body+additions)
            next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CompileStore').body.append(reader)
            path.write_text(ast.unparse(tree));old,new=identities(before,after)
            source=root/'original.sqlite';db=sqlite3.connect(source)
            db.executescript('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);CREATE TABLE passes(id INTEGER PRIMARY KEY,event TEXT);CREATE TABLE producers(id INTEGER PRIMARY KEY,expression TEXT);')
            event={'pass':'factor-simplify','proof':['same']*500}
            db.execute('INSERT INTO metadata VALUES (?,?)',('provenance',json.dumps({'compilerIdentity':old})))
            db.execute('INSERT INTO passes VALUES (?,?)',(1,json.dumps(event)));db.execute('INSERT INTO producers VALUES (1,?)',('R32(X1)',));db.commit();db.close()
            raw=source.read_bytes();destination=root/'candidate.sqlite';report=migrate(source,destination,before,after)
            self.assertEqual(source.read_bytes(),raw);self.assertEqual(report['passEvents'],1)
            candidate=sqlite3.connect(destination);self.assertEqual(decode_pass_event(candidate.execute('SELECT event FROM passes').fetchone()[0]),event)
            self.assertEqual(candidate.execute('SELECT expression FROM producers').fetchone()[0],'R32(X1)');candidate.close()
            path.write_text(path.read_text().replace('self.compiler.compile(expression)','self.compiler.compile(expression)+1'))
            with self.assertRaisesRegex(ValueError,'beyond pass storage'):identities(before,after)

if __name__=='__main__':unittest.main()
