import unittest
from qwen_validation_process_metrics import parse,run

class ProcessMetricsTests(unittest.TestCase):
    def test_real_child_transport_and_process_metrics(self):
        import sys,tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            raw,metrics=run([sys.executable,'-c','import sys;sys.stdout.buffer.write(sys.stdin.buffer.read())'],
                            data=b'input',stderr_path=Path(directory)/'metrics.log',timeout=10)
            self.assertEqual(raw,b'input');self.assertEqual(metrics['exitCode'],0)
            self.assertGreater(metrics['peakRssBytes'],0)
            self.assertIsNotNone(metrics['cpuUserSeconds'])

    def test_linux_and_darwin_rss_units_are_distinct(self):
        linux=parse(b'QWEN_PROCESS_METRICS|1.2|0.4|0.1|32\n','Linux')
        self.assertEqual(linux['peakRssBytes'],32768)
        self.assertEqual(linux['cpuUserSeconds'],0.4)
        mac=parse(b'1.2 real 0.4 user 0.1 sys\n32 maximum resident set size','Darwin')
        self.assertEqual(mac['peakRssBytes'],32)
        self.assertEqual(mac['cpuSystemSeconds'],0.1)
        self.assertIsNone(parse(b'no metrics','Linux')['peakRssBytes'])

if __name__=='__main__':unittest.main()
