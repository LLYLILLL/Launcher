"""서명과 실제 게임 검사를 거친 한국어판만 교체하는 포터블 실행기."""
from contextlib import contextmanager
import argparse
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import github_channel as github
from concurrent.futures import ThreadPoolExecutor
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PORT = ROOT / '.local/portable'
HOME = PORT / 'KoreanReview'
PROFILE = HOME / 'UserData'
HUB = PORT / 'manager'
INBOX = ROOT / '업데이트'
RELEASES = HUB / 'releases'
STATE = HUB / 'active.json'
VERIFY = PORT / 'UpdateCenter.exe'
LOG = HUB / 'manager.log'
LOCAL_BASE = {
    'data': 'GruntMods/Dune 2000 Gruntmods Edition 1.6.7/Dune 2000/data',
    'art': 'OpenD2K-0.0.7-windows-x64/UserData/artpacks',
}
LIMIT = 6 * 1024**3
SERIAL = re.compile(r'[1-9][0-9]{0,11}-[0-9a-f]{12}-[0-9a-f]{8}')
REQUIRED = {'bin/d2k-ko.exe', 'bin/SDL3.dll', 'assets/lang/ko/text_ko.tsv',
            'game/d2k.exe', 'game/SDL3.dll', 'proof/renderer.json'}
HIDE = subprocess.CREATE_NO_WINDOW


class Blocked(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise Blocked(reason)


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def atomic(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name('.' + uuid.uuid4().hex + '.tmp')
    try:
        with tmp.open('xb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf8')


def log(reason):
    with LOG.open('a', encoding='utf8') as f:
        print(time.strftime('%Y-%m-%d %H:%M:%S'), str(reason)[:1200], file=f)


@contextmanager
def locked():
    HUB.mkdir(parents=True, exist_ok=True)
    with (HUB / 'using.lock').open('a+b') as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise Blocked('게임이나 관리자가 실행 중입니다. 종료 후 다시 시도하십시오.') from None
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def valid_path(name):
    bad = {'CON','NUL','AUX','PRN',*(f'{t}{n}' for t in ('COM','LPT') for n in range(1,10))}
    return bool(name) and all(p and p not in ('.','..') and not p.endswith((' ','.'))
            and p.split('.')[0].upper() not in bad and not re.search(r'[\\:*?"<>|\x00-\x1f]', p)
            for p in name.split('/'))


def verify_signature(folder):
    info, sig = folder / 'manifest.json', folder / 'manifest.sig'
    require(1 <= info.stat().st_size <= 12_000_000 and sig.stat().st_size == 384,
            '배포 정보 형식을 확인하십시오.')
    code = subprocess.run([VERIFY, '--verify', info, sig], creationflags=HIDE, timeout=15).returncode
    require(code == 0, '배포 서명이 일치하지 않습니다.')
    raw = info.read_bytes()
    doc = json.loads(raw)
    require(doc['format'] == 'ko-portable-1' and type(doc['build']) is int
            and 0 < doc['build'] <= 999999999999, '지원하지 않는 배포 형식입니다.')
    files = doc['files']
    require(REQUIRED.issubset(files) and all(any(n.startswith(p) for n in files)
            for p in ('campaigns/emperor/', 'campaigns/gruntmods/', 'game/assets/', 'game/campaigns/')),
            '한국어판에 필요한 자료가 없습니다.')
    require(set(doc['bases']) == {'data','art'} and doc['locale'] == 'ko'
            and doc['render'] in ('reference', 'verified'), '호환되는 한국어판이 아닙니다.')
    names = set()
    for n, (size, h) in files.items():
        require(valid_path(n) and n.split('/')[0] in {'bin','assets','campaigns','game','proof','bases'}
                and n.casefold() not in names and type(size) is int and size >= 0
                and re.fullmatch('[0-9a-f]{64}', h), '배포 파일 목록 오류입니다.')
        names.add(n.casefold())
    require(sum(v[0] for v in files.values()) <= LIMIT, '설치 크기가 한도를 초과했습니다.')
    return doc, hashlib.sha256(raw).hexdigest()[:12]


def tree_id(folder, game_files=True):
    h = hashlib.sha256()
    items = sorted((p.relative_to(folder).as_posix().casefold(), p)
                   for p in folder.rglob('*') if p.is_file() and
                   (not game_files or (p.suffix.lower() not in ('.log','.sav') and
                    not p.name.lower().startswith('.env'))))
    require(items, '기본 게임 자료를 찾을 수 없습니다.')
    def entry(item):
        name,p=item
        return encode([name,p.stat().st_size,digest(p)])
    with ThreadPoolExecutor(max_workers=6) as pool:
        for record in pool.map(entry,items):
            h.update(record)
    return h.hexdigest()


def base_paths(slot, doc):
    result = {}
    for k, fixed in LOCAL_BASE.items():
        item = doc['bases'][k]
        require(item['source'] in ('fixed','bundled'), '지원하지 않는 기본 자료입니다.')
        result[k] = PORT / fixed if item['source'] == 'fixed' else slot / 'bases' / k
    return result


def check_files(slot, doc, full=False):
    for name, (size, h) in doc['files'].items():
        if full or name in REQUIRED or name.startswith('campaigns/'):
            p = slot / name
            require(p.is_file() and p.stat().st_size == size and digest(p) == h,
                    f'파일 손상 감지 · {name}')
    bases = base_paths(slot, doc)
    require((bases['data'] / 'UI_DATA/Text.UIB').is_file() and
            (bases['art'] / 'models-reimagined/models.ini').is_file(), '게임 또는 3D 자료가 없습니다.')
    if full:
        for k, folder in bases.items():
            require(tree_id(folder,doc['bases'][k].get('gameFiles',False)) == doc['bases'][k]['sha256'],
                    '기본 자료 버전 불일치 · ' + ('GruntMods' if k == 'data' else '3D 그래픽 팩'))
    proof = json.loads((slot / 'proof/renderer.json').read_bytes())
    require(proof['exe'] == doc['files']['bin/d2k-ko.exe'][1]
            and proof['mode'] == doc['render'], '렌더러 검증 기록 불일치')
    if doc['render'] == 'verified':
        require(proof['passed'] is True, '렌더러 품질 검사를 통과하지 못했습니다.')
    return bases


def inspect_slot(name, full=False):
    require(SERIAL.fullmatch(name), '설치 경로를 확인하십시오.')
    slot = RELEASES / name
    doc, ident = verify_signature(slot)
    require(name.startswith(f"{doc['build']}-{ident}-"), '버전 정보가 손상되었습니다.')
    check_files(slot, doc, full)
    return slot, doc


def read_state():
    for p in (STATE, HUB / 'last.json'):
        try:
            state = json.loads(p.read_bytes())
            if (state['history'] and all(SERIAL.fullmatch(x) for x in state['history'])
                    and type(state['highest']) is int):
                return state
        except (OSError, KeyError, TypeError, ValueError):
            continue
    require(not STATE.exists() and not (HUB/'last.json').exists(), '설치 기록을 읽을 수 없습니다.')
    return dict(history=[], highest=0)


def commit(state, name, build):
    new = dict(history=[name] + [n for n in state['history'] if n != name],
               highest=max(build, state['highest']))
    if state['history']:
        atomic(HUB / 'last.json', encode(state))
    atomic(STATE, encode(new))


def backup_profile():
    dst = HUB / 'backups' / (time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6])
    dst.mkdir(parents=True)
    for source in (PROFILE, HOME / 'campaigns'):
        if source.is_dir():
            shutil.copytree(source, dst / source.name, ignore=shutil.ignore_patterns(
                '*.log','editor-link.txt','previews'))
    return dst


def external_file(name):
    return name.startswith('game/') and not name.startswith('game/assets/fonts/ko/')


def render_file(name):
    return name.startswith(('bin/', 'proof/', 'game/assets/fonts/ko/'))


def inspect_archive(z,folder):
    for n,max_size in [('manifest.json',12_000_000),('manifest.sig',384)]:
        require(n in z.namelist() and z.getinfo(n).file_size<=max_size,'잘못된 배포 정보입니다.')
        (folder/n).write_bytes(z.read(n))
    return verify_signature(folder)


def copy_archive(z,folder,files,meta):
    names=set(z.namelist())
    require(len(names)==len(z.infolist()) and names==set(files)|meta,'배포 파일 목록이 일치하지 않습니다.')
    for n,(size,_) in files.items():
        require(z.getinfo(n).file_size==size,'배포 파일 크기가 일치하지 않습니다.')
        dest=folder/n
        dest.parent.mkdir(exist_ok=True,parents=True)
        with z.open(n) as source,dest.open('xb') as target:
            shutil.copyfileobj(source,target,1024*1024)


def unpack(archive,folder):
    with zipfile.ZipFile(archive) as z:
        doc,ident=inspect_archive(z,folder)
        files=doc['files']
        need=sum(i[0] for i in files.values())
        require(shutil.disk_usage(folder).free>need+128*1024**2,'설치할 디스크 공간이 부족합니다.')
        meta={'manifest.json','manifest.sig'}
        if 'renderer' not in doc:
            copy_archive(z,folder,files,meta)
            return doc,ident
        info=doc['renderer']
        require(type(info['build']) is int and 0<info['build']<=999999999999,'렌더러 버전 형식 오류')
        engine=doc['engine']
        require(re.fullmatch(r'\d+\.\d+\.\d+',engine),'기본 엔진 버전 오류')
        local=PORT/f'OpenD2K-{engine}-windows-x64'
        renderer=archive.parent/f"renderer-{info['build']}.zip"
        require(renderer.is_file() and digest(renderer)==info['sha256'],'호환되는 렌더러 파일이 필요합니다.')
        copy_archive(z,folder,{n:v for n,v in files.items() if not render_file(n) and not external_file(n)},meta)
        with zipfile.ZipFile(renderer) as other:
            copy_archive(other,folder,{n:v for n,v in files.items() if render_file(n)},set())
        for n in files:
            if external_file(n):
                dest=folder/n
                dest.parent.mkdir(exist_ok=True,parents=True)
                src=local/n[5:]
                require(src.is_file(),f'OpenD2K {engine} 기본 자료가 필요합니다.')
                shutil.copyfile(src,dest)
        return doc,ident


def run_game(slot, doc, test=None):
    game = slot / 'game'
    bases = base_paths(slot, doc)
    work = test if test else PROFILE
    work.mkdir(exist_ok=True, parents=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('D2K_', 'QA_'))}
    # 원작 버튼과 언어 파일이 같은 한국어판 경로를 사용한다.
    env.update(D2K_LANG_ROOT=str(slot),D2K_REVIEW_KO=str(slot))
    if doc['render']=='reference':
        env['D2K_KO_STOCK']='1'
    env.update(D2K_KO_MISSIONS=str(bases['data']/'Missions'),
               D2K_KO_STORIES=str(HOME/'campaigns'), D2K_CAMPAIGNS_DIR=str(game/'campaigns'),
               D2K_PREF_DIR=str(work))
    cmd = [slot/'bin/d2k-ko.exe', '--data', bases['data'], '--user-dir', work,
           '--saves-dir', work/'saves', '--artpack-dir', bases['art'], '--menu-style', 'enhanced']
    if test or not (work/'settings.ini').exists():
        cmd += ['--graphics-preset','3d']
    if test:
        env.update(SDL_AUDIO_DRIVER='dummy', D2K_QUIT_AFTER='85')
        common = cmd + '--mute --no-music --window 1280x720'.split()
        for kind in ('menu', 'battle'):
            shot = work / (kind + '.png')
            shot.unlink(missing_ok=True)
            options = (['--menu-page','main','--menu-screenshot',shot] if kind == 'menu' else
                       ['--smoke','--map','H1V2.MAP','--seed','104','--ticks','5','--frames','48','--screenshot',shot])
            result = subprocess.run(common + options, env=env, cwd=game, capture_output=True,
                                    creationflags=HIDE, timeout=100)
            text = (result.stdout + result.stderr).decode('utf8','replace')
            logfile = work/'opend2k.log'
            if logfile.exists():
                text += logfile.read_text(encoding='utf8',errors='replace')
            (work/(kind+'.log')).write_text(text,encoding='utf8')
            require(result.returncode == 0 and shot.is_file() and shot.stat().st_size > 10000,
                    '실행 검사에 실패했습니다 · ' + kind)
            if kind == 'battle':
                require('Map H1V2.MAP:' in text and '3D mode: SDL_gpu' in text and
                        'assets/lang/ko/text_ko.tsv' in text.replace('\\','/'), '한국어 3D 전투 검사 실패')
                if doc['render'] == 'verified':
                    require('KO renderer: verified terrain3_fs' in text and 'KO renderer: fallback' not in text, '최적화된 3D 렌더러를 사용할 수 없습니다.')
        return 0
    return subprocess.call(cmd, env=env, cwd=game, creationflags=HIDE)


def smoke(slot, doc):
    run_game(slot, doc, HUB/'checks'/(time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]))


def label(doc):
    return (f"한국어판 {doc['build']}  ·  OpenD2K {doc['engine']}  ·  GruntMods {doc['grunt']}"
            + ('  ·  3D 최적화' if doc['render'] == 'verified' else '  ·  기본 3D'))


def install(archive, first=False, repair=False):
    state = read_state()
    RELEASES.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RELEASES, prefix='incoming-') as folder:
        path = Path(folder)
        doc, ident = unpack(archive, path)
        build = doc['build']
        active = state['history'][0] if state['history'] else None
        require((first and not active) or doc['render'] == 'verified', '검증된 최적화 빌드가 필요합니다.')
        require(build > state['highest'] or
                (repair and build == state['highest'] and
                 any(n.startswith(f'{build}-{ident}-') for n in state['history'])),
                '이미 설치한 버전이거나 이전 버전입니다.')
        check_files(path, doc, full=True)
        name = f'{build}-{ident}-{uuid.uuid4().hex[:8]}'
        slot = RELEASES / name
        os.replace(path, slot)
    try:
        smoke(slot, doc)
        backup_profile()
        commit(state, name, build)
    except Exception:
        log(f'활성화 보류 · {name}')
        raise
    log('설치 완료 · ' + name)
    return '설치 완료\n' + label(doc)


def select(state, rollback=False, full=False):
    for i, name in enumerate(state['history']):
        if rollback and not i:
            continue
        try:
            slot, doc = inspect_slot(name, full or rollback or i > 0)
            if rollback or i > 0:
                smoke(slot, doc)
        except Exception as err:
            log(f'검사 실패 · {name} · {err}')
            continue
        if i > 0:
            backup_profile()
            commit(state, name, doc['build'])
            log('복구 · ' + name)
        return slot, doc
    raise Blocked('이전 정상 버전을 찾을 수 없습니다.' if rollback else
                  '실행 가능한 한국어판이 없습니다. 업데이트를 실행하십시오.')


def cached(source):
    items = []
    if source.is_dir():
        for item in source.glob('*.d2kup'):
            if re.fullmatch(r'[1-9][0-9]{0,11}\.d2kup', item.name):
                items.append((int(item.stem),item))
    return max(items,default=(0,None))


def download(build,path,renderer=False):
    with github.package(build,renderer) as r, path.open('wb') as f:
        while block:=r.read(1024*1024):
            require(f.tell()+len(block)<=(512 if renderer else 16)*1024**2,'배포 용량 초과')
            f.write(block)


def obtain(state):
    build=github.latest()
    if build < state['highest']:
        raise Blocked('서버의 이전 배포판은 설치하지 않습니다.')
    out=INBOX/f'{build}.d2kup'
    with tempfile.TemporaryDirectory(dir=INBOX) as tmp:
        folder=Path(tmp)
        patch=folder/out.name
        download(build,patch)
        with zipfile.ZipFile(patch) as z:
            doc,_=inspect_archive(z,folder)
        require(doc['build']==build,'한국어판 배포 번호 불일치')
        renderer=doc['renderer']
        revision=renderer['build']
        require(type(revision) is int and 0<revision<=999999999999,'렌더러 배포 번호 오류')
        target=INBOX/f'renderer-{revision}.zip'
        if not target.is_file() or digest(target)!=renderer['sha256']:
            binary=folder/target.name
            download(revision,binary,True)
            require(digest(binary)==renderer['sha256'],'렌더러 파일을 확인할 수 없습니다.')
            os.replace(binary,target)
        os.replace(patch,out)
    return build,out


def update(offline=False):
    state = read_state()
    INBOX.mkdir(exist_ok=True)
    if offline:
        build,candidate=cached(INBOX)
    else:
        build,candidate=obtain(state)
    if build > state['highest']:
        return install(candidate)
    try:
        slot, doc = inspect_slot(state['history'][0], full=True)
    except Exception:
        if candidate and build == state['highest']:
            return install(candidate, repair=True)
        slot, doc = select(state, full=True)
        return '이전 정상 버전 복구 완료\n' + label(doc)
    if build == state['highest'] and doc['build'] < build:
        return install(candidate, repair=True)
    message = ('새 배포 파일 없음' if not candidate else '설치 상태 확인 완료')
    return message + '\n' + label(doc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('status','update','rollback','launch','check','init','offline'))
    parser.add_argument('--package',type=Path)
    args = parser.parse_args()
    try:
        with locked():
            if args.action == 'status' and not read_state()['history']:
                print('설치 전 · 업데이트를 눌러 한국어판을 설치하십시오.')
                return 0
            if args.action == 'init' and args.package:
                print(install(args.package,first=True))
            elif args.action in ('update','offline'):
                print(update(args.action == 'offline'))
            else:
                slot, doc = select(read_state(), rollback=args.action == 'rollback',
                                   full=args.action == 'check')
                if args.action == 'launch':
                    return run_game(slot,doc)
                if args.action == 'check':
                    run_game(slot,doc,HUB/'checks/manual')
                if args.action == 'rollback':
                    print('이전 버전으로 복구했습니다.')
                print(label(doc))
            return 0
    except github.ChannelError as err:
        print(str(err))
        return 2
    except Exception as exc:
        if HUB.is_dir():
            log(str(exc) if isinstance(exc, Blocked) else type(exc).__name__)
        print(str(exc) if isinstance(exc, Blocked) else '작업 실패 · 설치 상태와 배포 경로를 확인하십시오.')
        return 2


if __name__ == '__main__':
    sys.exit(main())
