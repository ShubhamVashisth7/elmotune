#!/bin/bash
ACTION=$1
CGROUP_PATH=$2
VALUE=$3
USERNAME=$(logname)

case $ACTION in
    "create")
        sudo sh -c "mkdir '$CGROUP_PATH'"
        ;;
    "chown")
        OWNER=$(stat -c %U $CGROUP_PATH)
        if [ "$OWNER" == "$USERNAME" ]; then
            exit 0
        elif [ "$OWNER" != "root" ]; then
            echo "Owned by $OWNER, not root or $USERNAME"
            exit 1
        else
            USER_ID=$(id -u $USERNAME)
            GROUP_ID=$(id -g $USERNAME)
            sudo sh -c "chown $USER_ID:$GROUP_ID '$CGROUP_PATH'"
        fi
        ;;
    "write")
        sudo sh -c "echo $VALUE > $CGROUP_PATH"
        ;;
    *)
        exit 1
        ;;
esac