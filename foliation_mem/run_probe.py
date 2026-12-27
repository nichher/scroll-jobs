import probe, sys
if __name__ == '__main__':
    probe.install()
    from foliation import scroll
    scroll.main(sys.argv[1:])
