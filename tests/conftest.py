"""Never write test data into the user's actual SQLite archive."""
import os, tempfile, atexit, shutil
_testdir=tempfile.mkdtemp(prefix='specguard-tests-')
os.environ['SPECGUARD_DB']=os.path.join(_testdir,'tests.sqlite3')
os.environ['FORCE_OFFLINE']='1'
atexit.register(shutil.rmtree,_testdir,ignore_errors=True)
