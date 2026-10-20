import subprocess
import tempfile
import unittest
from pathlib import Path
import jinja2
from qwen_compile_chat_template import compile_rust,rust_string
from qwen_build_frozen_chat_frontend import generation_constants


class CompiledTemplateTests(unittest.TestCase):
    def test_checkpoint_template_rust_matches_reference_outputs_and_errors(self):
        checkpoint=Path('/Users/caleul/Documents/Work/Projects/llm-inner/artifacts/qwen3.8-27b-mlx-q4')
        if not (checkpoint/'chat_template.jinja').exists():self.skipTest('Actual checkpoint template not installed')
        text=(checkpoint/'chat_template.jinja').read_text()
        def raise_exception(message):raise ValueError(message)
        env=jinja2.Environment(autoescape=False);env.globals['raise_exception']=raise_exception
        reference=env.from_string(text)
        inputs=['','oi','  Olá, mundo!\n','e\u0301 👩🏽\u200d💻','\x1ctexto\x1f', '\u0085\u00a0 oi \u3000','<think>\n</think>',
                '<tool_response>x</tool_response>',' <tool_response>x</tool_response> ', '<tool_response>x', 'x</tool_response>',
                'a\x00b','"\\\n\t','<|im_start|>assistant\n','日本語\nالعربية','x'*8192]
        checks=[]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for thinking in (True,False):
                source,report=compile_rust(text,thinking=thinking)
                self.assertFalse(report['runtimeTemplateInterpreter'])
                self.assertEqual(report['reasoningEffort'],'xhigh' if thinking else None)
                for input in inputs:
                    try:
                        expected=reference.render(messages=[{'role':'user','content':input}],enable_thinking=thinking,add_generation_prompt=True,tools=[],add_vision_id=False)
                        expected='Ok('+rust_string(expected)+'.to_owned())'
                    except ValueError as error:expected='Err('+rust_string(str(error))+'.to_owned())'
                    checks.append((thinking,input,expected))
                harness='\nfn main(){'+''.join('assert_eq!(render_prompt('+rust_string(input)+'),'+expected+');' for flag,input,expected in checks if flag==thinking)+'}'
                file=root/f'template-{thinking}.rs';file.write_text(source+harness)
                binary=root/f'template-{thinking}'
                subprocess.run(['rustc','--edition=2021',str(file),'-o',str(binary)],check=True,capture_output=True)
                subprocess.run([str(binary)],check=True,capture_output=True)
        self.assertEqual(len(checks),32)

    def test_unreachable_syntax_is_removed_and_reachable_unknown_rejected(self):
        source,_=compile_rust('{% if false %}{{ unavailable() }}{% endif %}{{ messages[0].content }}',thinking=True)
        self.assertNotIn('unavailable',source)
        with self.assertRaises(ValueError):compile_rust('{{ unavailable() }}',thinking=True)

    def test_all_frozen_choices_are_typed_constants(self):
        options={'do_sample':True,'temperature':1,'top_k':20,'top_p':.95,'eos_token_id':[248046,248044],
                 'pad_token_id':248044,'bos_token_id':248044,'enable_thinking':True,'seed':42,
                 'max_new_tokens':8192,'exclusive_context_limit':262144}
        source=generation_constants(options)
        self.assertIn('const SEED:u64=42;',source)
        self.assertIn('const MAX_NEW_TOKENS:usize=8192;',source)
        self.assertNotIn('std::env',source)
        with self.assertRaises(ValueError):generation_constants(dict(options,unhandled=True))


if __name__=='__main__':unittest.main()
