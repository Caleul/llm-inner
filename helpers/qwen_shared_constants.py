"""Append-only bit-exact compiled constants; never activation state."""
import hashlib,json,sqlite3,struct
from pathlib import Path

class SharedConstants:
    def __init__(self,path,identity):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path)
        signature=json.dumps(identity,sort_keys=True,separators=(',',':'))
        tables={row[0] for row in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        prior=None
        if tables:
            if tables!={'metadata','constants'}:
                self.db.close();raise ValueError('Existing constant state has incompatible schema')
            prior=self.db.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
            if not prior:
                self.db.close();raise ValueError('Existing compiled constant state has no provenance')
            if prior[0]!=signature:
                self.db.close();raise ValueError('Compiled constant pool identity changed')
        self.db.executescript('CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);CREATE TABLE IF NOT EXISTS constants(id INTEGER PRIMARY KEY,word INTEGER UNIQUE NOT NULL);')
        if not prior:self.db.execute('INSERT INTO metadata VALUES (?,?)',('identity',signature));self.db.commit()
        self.identity=hashlib.sha256(signature.encode()).hexdigest()
    def word(self,word):
        if type(word) is not int or not 0<=word<2**32:raise ValueError('Exact U32 constant word required')
        row=self.db.execute('SELECT id FROM constants WHERE word=?',(word,)).fetchone()
        if row:return row[0]
        index=self.db.execute('SELECT COALESCE(MAX(id)+1,0) FROM constants').fetchone()[0]
        self.db.execute('INSERT INTO constants VALUES (?,?)',(index,word));return index
    def export(self,path):
        self.db.commit();path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp');digest=hashlib.sha256();count=0
        with temporary.open('wb') as stream:
            for index,word in self.db.execute('SELECT id,word FROM constants ORDER BY id'):
                if index!=count:raise ValueError('Noncontiguous constant pool')
                raw=struct.pack('<I',word);stream.write(raw);digest.update(raw);count+=1
        temporary.replace(path)
        return {'poolIdentity':self.identity,'prefixWords':count,'prefixSha256':digest.hexdigest(),'binary':str(path.resolve()),'bytes':count*4,'activationCache':False,'wholeModelParity':False}
    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def verify_prefix(record):
    count=record['prefixWords']
    if type(count) is not int or count<1:raise ValueError('Nonempty compiled constant pool required')
    remaining=count*4;digest=hashlib.sha256()
    with Path(record['binary']).open('rb') as stream:
        while remaining:
            raw=stream.read(min(remaining,1024*1024))
            if not raw:raise ValueError('Compiled constant prefix missing')
            digest.update(raw);remaining-=len(raw)
    if digest.hexdigest()!=record['prefixSha256']:raise ValueError('Compiled constant prefix changed')
    return count*4
