"""Build the integrated Rust owner; compilation is not numerical admission."""
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

MANIFEST='''[package]
name = "qwen-complete"
version = "0.1.0"
edition = "2021"
[dependencies]
tokenizers = { version = "=0.23.2", default-features = false, features = ["onig"] }
[profile.release]
codegen-units = 1
panic = "abort"
'''


VALIDATION_ENTRY=r"""fn main(){
    use std::io::{Read,Write};
    let mut bytes=Vec::new();std::io::stdin().read_to_end(&mut bytes).unwrap();
    assert!(!bytes.is_empty()&&bytes.len()%4==0);
    let input:Vec<f32>=bytes.chunks_exact(4).map(|p|f32::from_le_bytes(p.try_into().unwrap())).collect();
    let started=std::time::Instant::now();
    let joint=qwen_complete::predict_all(&input).unwrap();
    let joint_seconds=started.elapsed().as_secs_f64();
    let mut independent_seconds=0.0;
    let mut output=std::io::stdout().lock();
    for &value in &joint{output.write_all(&value.to_bits().to_le_bytes()).unwrap()}
    for row in 0..joint.len(){
        let started=std::time::Instant::now();
        let value=qwen_complete::predict_logit(&input,row).unwrap();
        independent_seconds+=started.elapsed().as_secs_f64();
        output.write_all(&value.to_bits().to_le_bytes()).unwrap();
    }
    eprintln!("jointSeconds={} independentTotalSeconds={} independentCalls={}",joint_seconds,independent_seconds,joint.len());
}
"""


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def embedded_assets(source):
    """Discover every literal asset in the generated owner, before invoking Cargo."""
    source=Path(source).resolve();text=source.read_text()
    pattern=r'\binclude_(?:bytes|str)!\s*\(\s*("(?:\\.|[^"\\])*")\s*\)'
    matches=list(re.finditer(pattern,text))
    if len(matches)!=len(re.findall(r'\binclude_(?:bytes|str)!',text)):
        raise ValueError('Embedded assets require explicit literal build paths')
    assets={}
    for match in matches:
        path=Path(json.loads(match[1]))
        path=(path if path.is_absolute() else source.parent/path).absolute()
        if not path.is_file():raise ValueError('Embedded build asset missing: '+str(path))
        assets[str(path)]=sha(path)
    return assets


def build(source,directory,*,cargo='cargo'):
    source=Path(source).resolve();directory=Path(directory).resolve()
    linkage=json.loads(source.with_suffix('.linkage.json').read_text())
    if linkage.get('completeDomainSourceBindings') is not True or linkage.get('sourceSha256')!=sha(source):
        raise ValueError('Compatible complete-domain source linkage required')
    if linkage.get('frozenTemplateAndGenerationSourceLinked') is not True:
        raise ValueError('Complete chat source must be integrated before executable construction')
    existing_report=directory/'executable-build-report.json'
    if existing_report.exists() and json.loads(existing_report.read_text()).get('sourceSha256')!=linkage['sourceSha256']:
        raise ValueError('Existing complete executable source changed; preserve previous build')
    directory.mkdir(parents=True,exist_ok=True)
    manifest=directory/'Cargo.toml'
    text=MANIFEST+'\n[lib]\nname = "qwen_complete"\npath = '+json.dumps(str(source))+'\n[[bin]]\nname = "qwen-complete"\npath = "main.rs"\n[[bin]]\nname = "qwen-logits-validation"\npath = "validation.rs"\n'
    if manifest.exists() and manifest.read_text()!=text:
        raise ValueError('Existing executable build provenance changed; preserved')
    if not manifest.exists():manifest.write_text(text)
    launcher=directory/'main.rs'
    entry='fn main(){qwen_complete::run_compiled_chat()}\n'
    if launcher.exists() and launcher.read_text()!=entry:
        raise ValueError('Existing executable entry changed; preserved')
    if not launcher.exists():launcher.write_text(entry)
    validation=directory/'validation.rs'
    if validation.exists() and validation.read_text()!=VALIDATION_ENTRY:
        raise ValueError('Existing logit validation entry changed; preserved')
    if not validation.exists():validation.write_text(VALIDATION_ENTRY)
    source_hash=sha(source)
    fixed_files={str(path):sha(path) for path in (manifest,launcher,validation)}
    assets=embedded_assets(source)
    fixed_files.update(assets)
    if linkage.get('sharedCompiledConstantBufferLinked'):
        constant_path=Path(linkage['sharedCompiledConstantBufferPath']).resolve()
        if sha(constant_path)!=linkage['sharedCompiledConstantBufferSha256']:
            raise ValueError('Compiled constant buffer changed before executable construction')
        fixed_files[str(constant_path)]=linkage['sharedCompiledConstantBufferSha256']
    provenance={'source':str(source),'sourceSha256':source_hash,'checkpointConfigSha256':linkage['checkpointConfigSha256'],
                'generationOptions':linkage['generationOptions'],'fixedFiles':fixed_files}
    provenance_path=directory/'build-provenance.json'
    if provenance_path.exists() and json.loads(provenance_path.read_text())!=provenance:
        raise ValueError('Existing build inputs changed; previous state preserved')
    if not provenance_path.exists():provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
    lock=directory/'Cargo.lock';start=time.monotonic()
    log=directory/'build.log'
    with log.open('ab') as stream:
        if not lock.exists():
            subprocess.run([cargo,'generate-lockfile','--manifest-path',str(manifest)],check=True,stdout=stream,stderr=stream)
        locked_hash=sha(lock)
        subprocess.run([cargo,'build','--release','--locked','--manifest-path',str(manifest)],check=True,stdout=stream,stderr=stream)
    if sha(source)!=source_hash or any(sha(path)!=expected for path,expected in fixed_files.items()):
        raise ValueError('Build inputs changed during compilation; executable not admitted')
    if sha(lock)!=locked_hash:raise ValueError('Dependency lock changed during compilation')
    binary=directory/'target/release/qwen-complete'
    if not binary.is_file():raise ValueError('Cargo returned without the complete executable')
    report={'executableBuilt':True,'checkpointConfigSha256':linkage['checkpointConfigSha256'],
            'generationOptions':linkage['generationOptions'],'binary':str(binary),'binarySha256':sha(binary),
            'binaryBytes':binary.stat().st_size,'sourceSha256':source_hash,'buildProvenanceSha256':sha(provenance_path),'dependencyLockSha256':locked_hash,
            'manifestSha256':sha(manifest),'entrySha256':sha(launcher),
            'logitValidationUsesSameRustLibrary':True,'validationEntrySha256':sha(validation),
            'validationOnlyExecutable':str(directory/'target/release/qwen-logits-validation'),
            'validationExecutableSha256':sha(directory/'target/release/qwen-logits-validation'),
            'embeddedAssetCount':len(assets),'embeddedAssetLogicalBytes':sum(Path(path).stat().st_size for path in assets),
            'embeddedAssetHashesVerifiedBeforeAndAfterBuild':True,
            'buildSeconds':time.monotonic()-start,
            'singleCompleteBinaryGenerated':True,'wholeModelParity':False,'wholeTextFlowParity':False,
            'scope':'Complete-domain linkage compiled; executable parity and resource comparisons required'}
    (directory/'executable-build-report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
