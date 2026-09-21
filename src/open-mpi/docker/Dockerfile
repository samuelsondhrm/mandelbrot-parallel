FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG UID=1000
ARG GID=1000

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential make pkg-config \
        libopencv-dev openmpi-bin libopenmpi-dev \
        openssh-server openssh-client \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 24.04 ships a default "ubuntu" user on UID/GID 1000; replace it so the
# in-container user matches the host user and bind-mounted files stay writable.
RUN (userdel -r ubuntu 2>/dev/null || true) \
    && groupadd -g "${GID}" mpi \
    && useradd -m -u "${UID}" -g "${GID}" -s /bin/bash mpi \
    && echo 'mpi:*' | chpasswd -e

# Passwordless SSH between nodes. The key pair lives only in this local image
# and no SSH port is published to the host.
RUN mkdir -p /run/sshd /home/mpi/.ssh \
    && ssh-keygen -q -t ed25519 -N '' -f /home/mpi/.ssh/id_ed25519 \
    && cp /home/mpi/.ssh/id_ed25519.pub /home/mpi/.ssh/authorized_keys \
    && printf 'Host *\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n  LogLevel ERROR\n' \
        > /home/mpi/.ssh/config \
    && chmod 700 /home/mpi/.ssh \
    && chmod 600 /home/mpi/.ssh/id_ed25519 /home/mpi/.ssh/authorized_keys /home/mpi/.ssh/config \
    && chown -R mpi:mpi /home/mpi/.ssh

# CMA (single-copy shared memory) is blocked inside containers; disable it to
# avoid warnings. Keep MPI traffic on the compose network interface.
ENV OMPI_MCA_btl_vader_single_copy_mechanism=none \
    OMPI_MCA_btl_tcp_if_include=eth0

WORKDIR /work
EXPOSE 22
CMD ["/usr/sbin/sshd", "-D", "-e"]
