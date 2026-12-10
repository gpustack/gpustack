# User Management

GPUStack has two user roles: `Admin` and `User`.

Admins can manage clusters, resources, models, users, and system settings.

Users can manage their own API keys and access the model APIs.

## Default Admin

On bootstrap, GPUStack creates a default admin user.

The initial password is saved in `<data-dir>/initial_admin_password`.

In the default setup, this file is located at `/var/lib/gpustack/initial_admin_password` inside the server container.

You can set a custom password for the default admin by using the `--bootstrap-password` flag when starting `GPUStack`.

## Password Requirements

A password set through the UI or the API must contain at least one uppercase letter, one lowercase letter, one digit, and one of the following special characters:

```
! @ # $ % ^ & * _ + .
```

The UI additionally limits passwords to 6–64 characters.

## Create User

1. Navigate to the `Users` page.
2. Click the `Add User` button.
3. Fill in `Name`, `Full Name`, `Password`, and select `Role` for the user.
4. Click the `Save` button.

## Update User

1. Navigate to the `Users` page.
2. Find the user you want to edit.
3. Click the `Edit` button in the `Operations` column.
4. Update the attributes as needed.
5. Click the `Save` button.

## Request Priority

A platform admin can give a user a default **inference request priority** through the API: the `request_priority` field on the user, a non-negative integer where a larger value means more urgent. It orders the user's requests among those waiting at the same model. An API key can override it for its own requests; see [API Key Management](api-key-management.md#request-priority) for how the priority is resolved and where it applies.

## Deactivate User

1. Navigate to the `Users` page.
2. Find the user you want to deactivate.
3. Click the `Deactivate Account` button in the `Operations` column.

## Activate User

1. Navigate to the `Users` page.
2. Find the user you want to activate.
3. Click the `Activate Account` button in the `Operations` column.

## Delete User

1. Navigate to the `Users` page.
2. Find the user you want to delete.
3. Click the ellipsis button in the `Operations` column, then select `Delete`.
4. Confirm the deletion.

!!! note

    The admin user cannot be deactivated or deleted from the UI.
